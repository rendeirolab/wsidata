from __future__ import annotations

import base64
import io
import warnings
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Generator, Literal

import numpy as np
import zarr
from anndata import AnnData
from ome_zarr.io import parse_url
from PIL.Image import Image, fromarray
from spatialdata import SpatialData, get_dask_backing_files
from spatialdata.models import SpatialElement

from .._utils import find_stack_level
from ..accessors import DatasetAccessor, FetchAccessor, IterAccessor
from ..reader import ReaderBase, SlideProperties
from .tile import TileSpec

if TYPE_CHECKING:
    from wsidata.reader.base import AssociatedImages

# Default of the deprecated format of WSIData.write, so that format=None warns
# too. Remove with format in 0.13.0
_UNSET = object()


def _warn_if_zarr_v2_format(sdata_formats) -> None:
    if sdata_formats is None:
        return
    formats = sdata_formats if isinstance(sdata_formats, list) else [sdata_formats]
    if any(getattr(fmt, "zarr_format", None) == 2 for fmt in formats):
        warnings.warn(
            "Writing to Zarr v2 format is deprecated in spatialdata and will "
            "be removed in a future version. Use Zarr v3 formats (the default) "
            "instead.",
            FutureWarning,
            stacklevel=find_stack_level(),
        )


class WSIData(SpatialData):
    """
    A container class combining :class:`SpatialData <spatialdata.SpatialData>`
    and a whole slide image reader.

    .. note::
       Use the :func:`open_wsi` function to create a WSIData object.

    By default, the whole slide image is not attached to the SpatialData.
    A thumbnail version of the whole slide image is attached for visualization purpose.

    .. list-table::
       :header-rows: 1

       * - **Content**
         - **Default key**
         - **Slot**
         - **Type**

       * - Whole slide image
         - :bdg-info:`wsi_thumbnail`
         - :bdg-danger:`images`
         - :class:`DataArray <xarray.DataArray>` (c, y, x) format

       * - Slide Properties
         - :bdg-info:`slide_properties`
         - :bdg-danger:`attrs`
         - :class:`SlideProperties <wsidata.SlideProperties>`

       * - Tissue contours
         - :bdg-info:`tissues`
         - :bdg-danger:`shapes`
         - :class:`GeoDataFrame <geopandas.GeoDataFrame>`

       * - Tile locations
         - :bdg-info:`tiles`
         - :bdg-danger:`shapes`
         - :class:`GeoDataFrame <geopandas.GeoDataFrame>`

       * - Tile specifications
         - :bdg-info:`tile_spec`
         - :bdg-danger:`attrs`
         - :class:`TileSpec <wsidata.TileSpec>`

       * - Features
         - :bdg-info:`{feature_key}_{tile_key}`
         - :bdg-danger:`tables`
         - :class:`AnnData <anndata.AnnData>`


    You can interact with WSIData using the following accessors:

    - :class:`fetch <wsidata.FetchAccessor>`: Access data from the WSIData object.
    - :class:`iter <wsidata.IterAccessor>`: Iterate over data in the WSIData object.
    - :class:`ds <wsidata.DatasetAccessor>`: Create deep learning datasets from the WSIData object.
    - To implement your own accessors, use :func:`register_wsidata_accessor <wsidata.register_wsidata_accessor>`.

    For analysis purpose, you can override two slide properties:

    - **microns per pixel (mpp)**: Using the :meth:`set_mpp` method.
    - **bounds**: Using the :meth:`set_bounds` method.

    Other Parameters
    ----------------
    reader : :class:`ReaderBase <wsidata.reader.ReaderBase>`
        A reader object that can interface with the whole slide image file.
    slide_properties_source : {'slide', 'sdata'}, default: 'sdata'
        Where the mpp and bounds come from when the SpatialData object already
        holds slide properties, as a reopened store does. The other slide
        properties always come from the reader.

        - "slide": from the reader.
        - "sdata": from the SpatialData object, as :meth:`set_mpp` and
          :meth:`set_bounds` set them, or from the reader if none is stored.

    Attributes
    ----------
    properties : :class:`SlideProperties <wsidata.SlideProperties>`
        The properties of the whole slide image.
    reader : :class:`ReaderBase <wsidata.reader.ReaderBase>`
        The reader object for interfacing with the whole slide image.
    wsi_store :
        The store path for the whole slide image.

    """

    TILE_SPEC_KEY = "tile_spec"
    SLIDE_PROPERTIES_KEY = "slide_properties"

    @classmethod
    def from_spatialdata(cls, sdata, reader=None, **kws):
        d = cls(
            images=sdata.images,
            labels=sdata.labels,
            shapes=sdata.shapes,
            tables=sdata.tables,
            points=sdata.points,
            attrs=sdata.attrs,
            reader=reader,
            **kws,
        )
        d.path = sdata.path
        return d

    def __init__(
        self,
        images=None,
        labels=None,
        shapes=None,
        tables=None,
        points=None,
        attrs=None,
        reader: ReaderBase = None,
        slide_properties_source: Literal["slide", "sdata"] = "sdata",
    ):
        self._reader = reader
        self._wsi_store = None
        self.slide_properties_source = slide_properties_source
        self._exclude_elements = set()
        super().__init__(
            images=images,
            labels=labels,
            shapes=shapes,
            tables=tables,
            points=points,
            attrs=attrs,
        )

        if slide_properties_source == "sdata":
            # Keep the mpp and bounds users set (set_mpp, set_bounds); the rest
            # is the reader's, as another reader may have written the store
            stored = self.attrs.get(self.SLIDE_PROPERTIES_KEY, {})
            for key in ("mpp", "bounds"):
                if stored.get(key) is not None:
                    setattr(reader.properties, key, stored[key])
        self.attrs[self.SLIDE_PROPERTIES_KEY] = reader.properties.to_dict()

    def __repr_texts(self):
        H, W = self.properties.shape
        dimension_text = f"{H}×{W} (h×w)"
        n_level = self.properties.n_level
        pyramid_text = f"{n_level} {'Pyramid' if n_level == 1 else 'Pyramids'}"
        mpp_text = "Unknown"
        if self.properties.mpp is not None:
            mpp_text = f"{self.properties.mpp:.2f} MPP"
        if self.properties.magnification is not None:
            mpp_text += f" ({int(self.properties.magnification)}X)"
        return dimension_text, pyramid_text, mpp_text

    def __repr__(self):
        dimension_text, pyramid_text, mpp_text = self.__repr_texts()

        return (
            f"WSI: {self.reader.file}\n"
            f"Reader: {self.reader.name}\n"
            f"Dimensions: {dimension_text}, {pyramid_text}\n"
            f"Pixel physical size: {self.properties.mpp} MPP\n"
            f"{super().__repr__()}"
        )

    def _repr_html_(self):
        spatialdata_repr = super().__repr__()
        dimension_text, pyramid_text, mpp_text = self.__repr_texts()

        return f"""
                <div style="display: flex; align-items: flex-start; gap: 10px;">
                    <img src="data:image/png;base64,{self._html_thumbnail}"
                    style="border: 1px solid #ddd; border-radius: 8px;
                    max-width: 300px; height: auto; flex-shrink: 0;">
                    <div>
                        <b>WSI:</b> {self.reader.file}<br>
                        <b>Reader:</b> {self.reader.name}<br>
                        <b>Dimensions:</b> {dimension_text}, {pyramid_text}<br>
                        <b>Pixel physical size:</b> {mpp_text}<br>
                        <pre style="padding: 8px; border-radius: 4px; font-size: 8pt">{spatialdata_repr}</pre>
                    </div>
                </div>"""

    def set_exclude_elements(self, elements):
        """Set the elements to be excluded from serialize to the WSIData object on disk."""
        self._exclude_elements.update(elements)

    def set_wsi_store(self, store: str | Path):
        """Set the on disk path for the WSIData."""
        self._wsi_store = Path(store)

    def _gen_elements(
        self, include_tables: bool = False
    ) -> Generator[tuple[str, str, SpatialElement | AnnData], None, None]:
        for i in super()._gen_elements(include_tables):
            if i[1] not in self._exclude_elements:
                yield i

    def close(self):
        """Close the reader object."""
        self.reader.detach_reader()

    @property
    def reader(self) -> ReaderBase:
        """The reader object for interfacing with the whole slide image."""
        return self._reader

    @property
    def properties(self) -> SlideProperties:
        """The properties of the whole slide image. See :class:`SlideProperties <wsidata.SlideProperties>`."""
        return self.reader.properties

    @property
    def raw_properties(self) -> dict:
        """The raw properties of the whole slide image."""
        return self.reader.raw_properties

    @property
    def associated_images(self) -> AssociatedImages:
        """The associated images in a key-value pair."""
        return self.reader.associated_images

    @property
    def scene(self) -> int:
        """The selected zero-based scene index."""
        return self.reader.scene

    @property
    def n_scenes(self) -> int:
        """The number of selectable scenes in the source image."""
        return self.reader.n_scenes

    @property
    def scene_names(self) -> tuple[str, ...]:
        """The names of all selectable scenes in the source image."""
        return self.reader.scene_names

    @property
    def wsi_store(self) -> str | Path:
        """The zarr store path for the associated data of the whole slide image."""
        return self._wsi_store

    @property
    def thumbnail(self) -> Image:
        """The thumbnail of the whole slide image."""
        return self.get_thumbnail(size=500, as_array=False)

    @cached_property
    def _html_thumbnail(self) -> str:
        buffer = io.BytesIO()
        image = self.get_thumbnail(size=250, as_array=False)
        image.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    @property
    def name(self) -> str:
        """The file name of the whole slide image."""
        return Path(self.reader.file).name

    def tile_spec(self, key: str) -> TileSpec | None:
        """
        Get the :class:`TileSpec` for a collection of tiles.

        Parameters
        ----------
        key : str
            The key of the tiles.

        """
        if self.TILE_SPEC_KEY in self.attrs:
            spec = self.attrs[self.TILE_SPEC_KEY].get(key)
            if spec is not None:
                return TileSpec(**spec)

    def set_mpp(self, mpp):
        """Set the microns per pixel (mpp) of the whole slide image.
        This will override the recorded mpp in the slide properties.
        Could be useful when the mpp is not recorded in the image file.

        Parameters
        ----------
        mpp : float
            The microns per pixel.

        """
        self.properties.mpp = mpp
        self.attrs[self.SLIDE_PROPERTIES_KEY]["mpp"] = mpp

    def set_bounds(self, bounds: tuple[int, int, int, int]):
        """Set the bounds of the whole slide image.

        Parameters
        ----------
        bounds : tuple[int, int, int, int]
            The bounds of the whole slide image in the format [x, y, width, height].

        """
        # Plain int lists: attrs are written to the store as JSON
        bounds = [int(v) for v in bounds]
        self.properties.bounds = bounds
        self.attrs[self.SLIDE_PROPERTIES_KEY]["bounds"] = list(bounds)

    def read_region(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
        level: int = 0,
        **kwargs,
    ) -> np.ndarray[np.uint8]:
        """Read a region from the whole slide image.

        Parameters
        ----------
        x : int
            The x-coordinate at level 0.
        y : int
            The y-coordinate at level 0.
        width : int
            The width of the region in pixels.
        height : int
            The height of the region in pixels.
        level : int, default: 0
            The pyramid level.

        """
        if self.reader is None:
            raise ValueError("The reader object is not attached.")
        return self.reader.get_region(x, y, width, height, level=level, **kwargs)

    def get_thumbnail(self, size=500, as_array=False) -> np.ndarray[np.uint8] | Image:
        """Get the thumbnail of the whole slide image.

        Parameters
        ----------
        as_array : bool, default: False
            Return as numpy array.

        """
        img = self.reader.get_thumbnail(size=size)
        if as_array:
            return img
        else:
            return fromarray(img)

    def write(
        self,
        file_path=None,
        overwrite: bool = True,
        consolidate_metadata: bool = True,
        sdata_formats=None,
        *,
        format=_UNSET,
        **kwargs,
    ):
        """Write the WSIData to a zarr store.

        Writing to an existing store rewrites it: the store is deleted first,
        then the attrs and every element are written again. Attrs that cannot
        be written raise a TypeError before the store is deleted. An
        interrupted write leaves an incomplete store, which :func:`open_wsi`
        cannot read: delete it and write again. Write a store from one process
        at a time.

        Images, labels and points read from a store load their data lazily from
        its files, so a store they read from cannot be deleted, and writing to
        it raises a ValueError. Save the elements you added or changed with
        :meth:`write_element` instead, and changed attrs, such as tile specs,
        with :meth:`write_attrs`.

        Images that :func:`open_wsi` attached without ``save_images`` or
        ``save_thumbnail`` are not written.

        Parameters
        ----------
        file_path : str or Path, optional
            The store to write to. By default, the store from :func:`open_wsi`,
            or else the path the WSIData was read from.
        overwrite : bool, default: True
            Whether to rewrite an existing store.
        consolidate_metadata : bool, default: True
            Whether to consolidate the metadata of the store.
        sdata_formats : optional
            The formats to write in, see
            :meth:`SpatialData.write <spatialdata.SpatialData.write>`.
            Writing to Zarr v2 formats is deprecated; use Zarr v3 (the default).
        format : optional
            Deprecated alias of ``sdata_formats``, to be removed in 0.13.0.
        **kwargs
            Additional keyword arguments forwarded to
            :meth:`SpatialData.write <spatialdata.SpatialData.write>` (e.g.
            ``update_sdata_path``, ``shapes_geometry_encoding``,
            ``raster_compressor``, ``convert_table_strings_to_categoricals``).

        """
        if format is not _UNSET:
            # Remove format in 0.13.0
            if sdata_formats is not None:
                raise TypeError(
                    "WSIData.write() got both format and sdata_formats, "
                    "pass sdata_formats only."
                )
            warnings.warn(
                "WSIData.write(format=...) is deprecated and will be removed in "
                "wsidata 0.13.0. Use sdata_formats, the name SpatialData.write "
                "uses since spatialdata 0.7.0.",
                FutureWarning,
                stacklevel=find_stack_level(),
            )
            sdata_formats = format
        _warn_if_zarr_v2_format(sdata_formats)
        if file_path is not None:
            file_path = Path(file_path)
            if self.path is None:
                self.path = file_path
        else:
            if self._wsi_store is None and self.path is None:
                raise ValueError(
                    "The store path for the WSIData is not set. "
                    "Please set the store path before saving."
                )
            file_path = self._wsi_store or self.path
        # spatialdata deletes the store before it writes the attrs, so first
        # write them the same way to a store in memory
        try:
            zarr.open_group(zarr.storage.MemoryStore(), mode="w").attrs.put(self.attrs)
        except TypeError as e:
            raise TypeError(
                f"Cannot write the attrs, so {file_path} was left unchanged: {e}"
            ) from e
        super().write(
            file_path=file_path,
            overwrite=overwrite,
            consolidate_metadata=consolidate_metadata,
            sdata_formats=sdata_formats,
            **kwargs,
        )

    def write_element(self, element_name, overwrite=False, **kwargs):
        """Write an element, or a list of elements, to the store.

        See :meth:`SpatialData.write_element <spatialdata.SpatialData.write_element>`.
        With ``overwrite=True``, an element already in the store is deleted from
        it, then written. An element that still loads its data lazily from
        those files raises a ValueError instead.

        """
        _warn_if_zarr_v2_format(kwargs.get("sdata_formats"))
        if overwrite and isinstance(element_name, str) and self.path is not None:
            for element_type, name, _ in self.gen_elements():
                if name == element_name and (self.path / element_type / name).exists():
                    # spatialdata writes into the folder of the element on disk,
                    # where the old parquet files of points stay and images
                    # fail. delete_element_from_disk refuses to delete the
                    # files that an element still loads lazily
                    self.delete_element_from_disk(name)
        super().write_element(element_name, overwrite=overwrite, **kwargs)

    def to_spatialdata(self) -> SpatialData:
        """
        Convert the WSIData object to a SpatialData object.

        .. note::
            This is not a deep copy operation.
            Any changes to the returned SpatialData will affect the original WSIData.

        """
        return SpatialData(
            images=self.images,  # noqa
            labels=self.labels,  # noqa
            shapes=self.shapes,  # noqa
            tables=self.tables,
            points=self.points,  # noqa
            attrs=self.attrs,
        )

    def _validate_can_safely_write_to_path(
        self,
        file_path: str | Path,
        overwrite: bool = False,
        saving_an_element: bool = False,
    ) -> None:
        if isinstance(file_path, str):
            file_path = Path(file_path)

        if not isinstance(file_path, Path):
            raise ValueError(
                f"file_path must be a string or a Path object, type(file_path) = {type(file_path)}."
            )

        if Path(file_path).exists():
            if parse_url(file_path, mode="r") is None:
                raise ValueError(
                    "The target file path specified already exists, and it has been detected to not be a Zarr store. "
                    "Overwriting non-Zarr stores is not supported to prevent accidental data loss."
                )
            if not overwrite:
                raise ValueError(
                    "The Zarr store already exists. Use `overwrite=True` to try overwriting the store."
                    "Please note that only Zarr stores not currently in used by the current SpatialData object can be "
                    "overwritten."
                )
            # Unlike SpatialData, allow writing back into the store the object was
            # read from, the usual wsidata workflow. Overwriting deletes the target
            # first, so refuse only when lazily loaded elements read from it.
            target = file_path.resolve()
            if any(
                Path(f).resolve().is_relative_to(target)
                for f in get_dask_backing_files(self)
            ):
                raise ValueError(
                    f"Cannot overwrite {file_path}: lazily loaded elements (images, "
                    "labels or points read from this store) still read their data from "
                    "files in it, and overwriting deletes those files first. Write to "
                    "a different location, or save the elements you added or changed "
                    "with `write_element()`."
                )

    def _check_feature_key(self, feature_key, tile_key=None):
        msg = f"{feature_key} doesn't exist"
        if feature_key in self:
            return feature_key
        else:
            if tile_key is not None:
                feature_key = f"{feature_key}_{tile_key}"
                if feature_key in self:
                    return feature_key
                msg = f"Neither {feature_key} or {feature_key}_{tile_key} exist"

        raise KeyError(msg)

    # Define default accessors as property,
    # this will enable auto-completion in IDE
    # For extension, user can define their own accessors
    # using register_wsidata_accessor
    @cached_property
    def fetch(self):
        return FetchAccessor(self)

    @cached_property
    def iter(self):
        return IterAccessor(self)

    @cached_property
    def ds(self):
        return DatasetAccessor(self)
