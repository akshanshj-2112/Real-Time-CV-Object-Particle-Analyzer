import numpy as np

from particle_analyzer.postprocess import merge_tiles, miles_lantuejoul_weight, split_border
from particle_analyzer.tiling import auto_grid, generate_tiles
from particle_analyzer.types import Instance


def box(x, y, w, h, tile=0, seam=False, score=0.9, size=400):
    m = np.zeros((size, size), np.uint8)
    m[y : y + h, x : x + w] = 1
    inst = Instance.from_mask(m, score=score, tile=tile)
    inst.touches_seam = seam
    return inst


def test_tiles_cover_the_whole_image():
    w, h = 1001, 777
    cover = np.zeros((h, w), bool)
    for t in generate_tiles(w, h, 3, 0.2):
        cover[t.y1 : t.y2, t.x1 : t.x2] = True
    assert cover.all()


def test_auto_grid():
    assert auto_grid(640, 640, 960) == 1
    assert auto_grid(3072, 2048, 960) == 2
    assert auto_grid(6000, 4000, 960) == 4


def test_same_particle_from_two_tiles_is_merged():
    a = box(100, 100, 40, 40, tile=0)
    b = box(101, 100, 40, 40, tile=1)
    assert len(merge_tiles([a, b])) == 1


def test_seam_fragment_is_dropped_in_favour_of_whole_particle():
    whole = box(100, 100, 40, 40, tile=0, score=0.6)
    fragment = box(100, 100, 15, 40, tile=1, seam=True, score=0.95)
    kept = merge_tiles([fragment, whole])
    assert kept == [whole]


def test_satellite_inside_large_particle_survives():
    """v1 used bbox containment and deleted this real satellite."""
    big = box(100, 100, 120, 120, tile=0)
    sat = box(150, 150, 10, 10, tile=0)
    assert len(merge_tiles([big, sat])) == 2


def test_border_split():
    inside, edge = box(50, 50, 20, 20), box(0, 50, 20, 20)
    kept, excluded = split_border([inside, edge], 400, 400)
    assert kept == [inside] and excluded == [edge]


def test_miles_lantuejoul_weight_grows_with_size():
    assert miles_lantuejoul_weight((0, 0, 10, 10), 100, 100) < miles_lantuejoul_weight((0, 0, 50, 50), 100, 100)
