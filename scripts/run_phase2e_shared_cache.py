from pathlib import Path

from avm.diagnostics.phase2e_shared_cache import build_phase2e_shared_cache

if __name__ == "__main__":
    result = build_phase2e_shared_cache(repo_root=Path(__file__).resolve().parents[1])
    print(f"cache={result['cache_path']}")
    print(f"sha256={result['cache_sha256']}")
