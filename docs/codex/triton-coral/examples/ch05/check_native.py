"""Check the ch05 TTS port and native code against the pinned SDK and Triton headers."""
import argparse
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
ASCEND = "5a0947cc96edfdca91b986cb3f82f02cc2e54262"
NAMES = {
    "include": ("TritonStructuredDialect.td", "TritonStructuredDialect.h"),
    "lib": ("TritonStructuredDialect.cpp", "TritonStructuredOps.cpp"),
}
TABLEGEN = {
    "TritonStructuredDialect.h.inc": ("-gen-dialect-decls", "-dialect=tts"),
    "TritonStructuredDialect.cpp.inc": ("-gen-dialect-defs", "-dialect=tts"),
    "TritonStructuredOps.h.inc": ("-gen-op-decls",),
    "TritonStructuredOps.cpp.inc": ("-gen-op-defs",),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--triton", type=Path, required=True)
    parser.add_argument("--triton-build", type=Path, required=True)
    parser.add_argument("--ascend-src", type=Path, required=True)
    args = parser.parse_args()
    sdk_bin = args.sdk / "bin"
    with tempfile.TemporaryDirectory(prefix="coral-tts-native-") as directory:
        scratch = Path(directory)
        target = scratch / "Dialect/TritonStructured/IR"
        target.mkdir(parents=True)
        for layer, names in NAMES.items():
            for name in names:
                source = f"third_party/ascend/{layer}/Dialect/TritonStructured/IR/{name}"
                contents = subprocess.check_output(
                    ["git", "-C", args.ascend_src, "show", f"{ASCEND}:{source}"])
                (target / name).write_bytes(contents)
        td = target / "TritonStructuredDialect.td"
        # LLVM 24 removed this dialect-level setting.
        old = "  let usePropertiesForAttributes = 1;\n"
        text = td.read_text()
        assert text.count(old) == 1
        td.write_text(text.replace(old, "", 1))
        includes = ("-I", args.sdk / "include", "-I", args.triton / "include")
        for generated, flags in TABLEGEN.items():
            subprocess.run([sdk_bin / "mlir-tblgen", *flags, *includes, td,
                            "-o", target / generated], check=True)
        command = [sdk_bin / "clang++", "-std=c++20", "-fsyntax-only", *includes,
                   "-I", args.triton_build / "include", "-I", scratch]
        for source in (target / "TritonStructuredDialect.cpp", target / "TritonStructuredOps.cpp",
                       ROOT / "ResolveStructuredState.cpp", ROOT / "StaticTransposeLowering.cpp",
                       ROOT / "StandardPipeline.cpp", ROOT / "StructuredBuilders.cpp"):
            subprocess.run([*command, source], check=True)
            print(f"PASS {source.name}", flush=True)
    print("PASS ch05 native: TableGen and 6 C++ translation units (syntax)")


if __name__ == "__main__":
    main()
