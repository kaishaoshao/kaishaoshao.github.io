"""协议 2 适配器骨架：校验请求后明确失败，绝不伪造执行证据。

真实适配器实现同一个命令行接口：

    python adapter.py --request request.json --response response.json

它需要从教程的 ``kernels`` 包按函数名导入 Triton 源码，完成编译、装载、执行，
再按 ``run_stage.verify_response()`` 的要求写出 artifacts 与 results。
本 stub 只做三件事：

1. 读取 ``request.json``，核对 protocol、nonce、request_sha256 与必要字段；
2. 把请求摘要写到 stderr，确认调用链和请求内容；
3. 以退出码 2 失败，让 ``run_stage.py`` 明确报 "adapter failed"。

用法（在文档仓库根目录）::

    export CORAL_ADAPTER="$CORAL_TUTORIAL/adapter_stub.py"
    "$CORAL_PYTHON" "$CORAL_TUTORIAL/run_stage.py" --stage S3 --case S3.cache \
        --adapter "$CORAL_ADAPTER" --output /tmp/coral-stub

看到 ``FAIL: adapter failed for S3.cache`` 说明请求已生成、适配器被调用。
这不会让任何门禁通过；响应格式与校验规则见 ``run_stage.verify_response()``。
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys


def fail(code, message):
    print(f"{code}: {message}", file=sys.stderr)
    return 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--response", type=Path, required=True)
    args = parser.parse_args()

    try:
        request = json.loads(args.request.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return fail("STUB_BAD_REQUEST", f"cannot read {args.request}: {error}")

    if request.get("protocol") != 2:
        return fail("STUB_BAD_REQUEST", "protocol must be 2")
    if not isinstance(request.get("nonce"), str) or not request["nonce"]:
        return fail("STUB_BAD_REQUEST", "nonce must be a non-empty string")

    claimed = request.get("request_sha256")
    payload = {key: value for key, value in request.items() if key != "request_sha256"}
    actual = hashlib.sha256(
        json.dumps(payload, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    if claimed != actual:
        return fail("STUB_BAD_REQUEST", "request_sha256 does not match the request body")
    if not isinstance(request.get("kernel_source_sha256"), str):
        return fail("STUB_BAD_REQUEST", "kernel_source_sha256 is missing")

    # 真实适配器在这里编译、装载并执行 request["steps"]。
    # 本 stub 不产生任何 ELF、trace 或 outputs。
    print(
        "STUB_NO_DEVICE: case={id} mode={mode} steps={steps} nonce={nonce}".format(
            id=request.get("id", "?"),
            mode=request.get("mode", "?"),
            steps=len(request.get("steps", [])),
            nonce=request["nonce"][:8],
        ),
        file=sys.stderr,
    )
    print(
        "STUB_NO_DEVICE: no Coral device or RTL attached; refusing to fabricate "
        "execution evidence.",
        file=sys.stderr,
    )
    print(
        "STUB_NO_DEVICE: implement the response contract in "
        "run_stage.verify_response() before returning 0.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main())
