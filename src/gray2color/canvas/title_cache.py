class TileCache:
    def __init__(self, tile_size=256, max_tiles=64):
        self.tile_size = tile_size
        self.max_tiles = max_tiles
        self.cache = {}

    def get_tile(self, image, tx, ty):
        key = (tx, ty)
        if key not in self.cache:
            x0 = tx * self.tile_size
            y0 = ty * self.tile_size
            tile = image[y0:y0 + self.tile_size, x0:x0 + self.tile_size].copy()
            if len(self.cache) >= self.max_tiles:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = tile
        return self.cache[key]

    def invalidate_rect(self, x0, y0, x1, y1):
        tx0 = x0 // self.tile_size
        tx1 = (x1 - 1) // self.tile_size
        ty0 = y0 // self.tile_size
        ty1 = (y1 - 1) // self.tile_size
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                self.cache.pop((tx, ty), None)