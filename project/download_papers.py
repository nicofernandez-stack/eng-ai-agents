import time, urllib.request
from pathlib import Path

PAPERS = {
    "2112.03227": "v4", "2212.06817": "v2", "2304.13705": "v1", "2308.12952": "v3",
    "2303.04137": "v5", "2306.03310": "v2", "2310.08864": "v9", "2307.15818": "v1",
    "2411.19650": "v1", "2403.12945": "v2", "2405.12213": "v2", "2406.09246": "v3",
    "2410.07864": "v2", "2412.14058": "v4", "2405.05941": "v1", "2409.12514": "v5",
    "2412.10345": "v3", "2410.24164": "v4", "2503.22020": "v1", "2503.19757": "v2",
    "2501.09747": "v1", "2503.14734": "v2", "2504.19854": "v1", "2502.19645": "v2",
    "2505.19789": "v4", "2509.09674": "v1", "2506.01844": "v1", "2501.15830": "v5",
    "2505.06111": "v3", "2504.16054": "v1", "2510.13626": "",
}

out = Path("kdb/papers")
out.mkdir(parents=True, exist_ok=True)
for arxiv_id, version in PAPERS.items():
    target = out / f"{arxiv_id}.pdf"
    if target.exists() and target.stat().st_size > 0:
        print("have", target)
        continue
    url = f"https://arxiv.org/pdf/{arxiv_id}{version}"
    print("get ", url)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    data = urllib.request.urlopen(req).read()
    if not data.startswith(b"%PDF"):
        raise SystemExit(f"{url} did not return a PDF")
    target.write_bytes(data)
    time.sleep(3)
print("done:", len(list(out.glob("*.pdf"))), "PDFs in", out)