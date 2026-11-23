"""S10 cases combining physical scheduling with memory tiers."""

from .inputs import vector
from .s8_dot import matmul_i8


def add_cases(add):
    path = ["hbf", "dram", "dtcm", "dram"]
    add("S7.tiers.mask15", "S10", [vector(257, 16, region="hbf")], cores=15,
        features=("schedule", "dma"), storage_path=path, buffer_policy="single")
    add("S10.dma-mid", "S10", [vector(257, 16, region="hbf")], cores=15,
        features=("schedule", "dma"), storage_path=path, error="NC_DMA_ERROR",
        fault={"engine": "dma", "after_bytes": 16})
    add("S8.dot.17x19x35.mask15", "S10", [matmul_i8(17, 19, 35, region="dram")], cores=15,
        features=("zvt", "schedule", "dma"), abi_version=3)
    add("S9.overlap", "S10", [vector(257, 16, region="hbf")], cores=15,
        features=("schedule", "dma", "overlap"), storage_path=path,
        buffer_policy="double", compare_single_buffer=True)
