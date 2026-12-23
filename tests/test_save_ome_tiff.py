import numpy as np
import pytest

pyvips = pytest.importorskip("pyvips")

from valis import slide_io  # noqa: E402


@pytest.mark.parametrize("compression", ["deflate", "lzw", "jpeg"])
def test_pyramid_levels_keep_intensity(tmp_path, compression):
    # libvips < 8.15.2 wrote dark lower levels for deflate/lzw pyramids
    a = np.random.default_rng(0).integers(150, 255, (2048, 2048, 3), dtype=np.uint8)
    img = pyvips.Image.new_from_memory(a.tobytes(), 2048, 2048, 3, "uchar").copy(interpretation="srgb")
    dst = str(tmp_path / f"t_{compression}.ome.tiff")
    slide_io.save_ome_tiff(img, dst, compression=compression, Q=95 if compression == "jpeg" else 100)
    level0 = pyvips.Image.new_from_file(dst).avg()
    n_levels = 1
    while True:
        try:
            lvl = pyvips.Image.new_from_file(dst, subifd=n_levels - 1)
        except pyvips.Error:
            break
        assert abs(lvl.avg() - level0) < 2, f"level {n_levels} mean {lvl.avg():.1f} vs {level0:.1f}"
        n_levels += 1
    assert n_levels >= 2
