"""Download one tiny, unmodified EPA official profile; record exact provenance."""
import hashlib
import json
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]


def main():
    folder = ROOT/"examples"/"open_source_integration"/"cmaq_official"
    folder.mkdir(parents=True, exist_ok=True)
    url = "https://raw.githubusercontent.com/USEPA/CMAQ/5.0.2/models/ICON/prof_data/cb05_ae6_aq/ic_profile_CB05.dat"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    if not 100 < len(response.content) < 500_000:
        raise ValueError("拒绝非预期大小的官方样例")
    path = folder/"ic_profile_CB05.dat"
    path.write_bytes(response.content)
    manifest = {"source": url, "model_version": "CMAQ 5.0.2", "format": "official ICON ASCII profile",
                "bytes": len(response.content), "sha256": hashlib.sha256(response.content).hexdigest(),
                "unchanged": True, "native_netcdf_benchmark": False,
                "limitation": "旧版官方 profile 用于验证 PseudoNetCDF 读取；不是 5.5 原生完整 I/O API NetCDF/MCIP 示例"}
    (folder/"source_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
