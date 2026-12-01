"""Recheck versioned primary bibliographic records. Uses only the Python standard library."""
import argparse
import difflib
import json
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
NEURIPS = "https://proceedings.neurips.cc/paper_files/paper"
MLSYS = "https://proceedings.mlsys.org/paper_files/paper"
DEEP = "091d508330867de3e77c00c2c1afda14bb6e1219"
FLUX = "19831ca2d820e3e782ed1d15d8b52d0898b78b26"


def proceedings(host, year, key):
    return f"{host}/{year}/hash/{key}-Abstract-Conference.html"


SOURCES = [
    ("echo", "article", "https://arxiv.org/abs/2610.14277v1"),
    ("echomoe", "article", "https://arxiv.org/abs/2611.22215v1"),
    ("deepep", "software", f"deepseek-ai/DeepEP/commits/{DEEP}"),
    ("fp8_flow", "article", proceedings(MLSYS, 2026, "9cb295d4dce6db99f01e0dd512e46ba0")),
    ("exflow", "doi", "10.1109/IPDPS57955.2024.00086"),
    ("aq_sgd", "article", proceedings(NEURIPS, 2022, "7a43b8eb92cd5f652b78eeee3fb6f910")),
    ("ac_sgd", "article", "https://arxiv.org/abs/2206.01299v3"),
    ("nvidia_pr", "software", "NVIDIA/Model-Optimizer/pulls/2660"),
    ("quarot", "article", proceedings(NEURIPS, 2024, "b5b939436789f76f08b9d0da5e81af7c")),
    ("wyner_ziv", "doi", "10.1109/TIT.1976.1055508"),
    ("neural_wz", "doi", "10.1109/JSAIT.2024.3393429"),
    ("flux_paper", "article", "https://arxiv.org/abs/2406.06858v5"),
    ("flux_software", "software", f"bytedance/flux/commits/{FLUX}"),
    ("comet", "article", proceedings(MLSYS, 2025, "e27ea0cd50b798ff8942caf9203f0992")),
    ("lsh_moe", "article", proceedings(NEURIPS, 2024, "61674667d642ae52f6bb281bea90ee29")),
    ("dpcm", "doi", "10.1002/j.1538-7305.1966.tb01052.x"),
    ("integer_network", "doi", "10.1109/CVPR.2018.00286"),
]
SECONDARY_VERSIONS = {
    "exflow": "https://arxiv.org/abs/2401.08383v2",
    "neural_wz": "https://arxiv.org/abs/2310.16961v1",
}


def get(url):
    req = Request(url, headers={"User-Agent": "Rectification-bibliography-audit/1.0"})
    with urlopen(req, timeout=35) as resp:
        return resp.read()


class Citation(HTMLParser):
    def __init__(self):
        super().__init__()
        self.fields = {}

    def handle_starttag(self, tag, attrs):
        data = dict(attrs)
        name = data.get("name", "")
        if tag == "meta" and name.startswith("citation_") and "content" in data:
            self.fields.setdefault(name[9:], []).append(data["content"])


def article(url):
    parser = Citation()
    parser.feed(get(url).decode())
    f = parser.fields
    r = {"title": f["title"][0], "authors_family_first": f["author"], "url": url}
    for key in ("journal_title", "volume", "doi", "firstpage", "lastpage", "publication_date", "arxiv_id", "online_date", "date"):
        if key in f:
            r[key] = f[key][0]
    if "journal_title" not in r:
        assert "arxiv_id" in r
        r["journal_title"] = "arXiv preprint"
    return r


def doi_record(key, doi):
    api = f"https://api.crossref.org/works/{doi}"
    data = json.loads(get(api))["message"]
    names = []
    for a in data["author"]:
        suffix = ", " + a["suffix"] if a.get("suffix") else ""
        names.append(f"{a['family']}{suffix}, {a['given']}")
    r = {"title": data["title"][0], "authors_family_first": names, "journal_title": data["container-title"][0],
         "publication_date": "-".join(str(n) for n in data["issued"]["date-parts"][0]),
         "doi": data["DOI"], "url": f"https://doi.org/{doi}", "metadata_url": api}
    for field in ("volume", "issue", "page"):
        if field in data:
            r[field] = data[field]
    if key in SECONDARY_VERSIONS:
        other = article(SECONDARY_VERSIONS[key])
        assert other["title"].casefold() == r["title"].casefold()
        r["arxiv_version"] = other
    return r


def software(repo):
    api = f"https://api.github.com/repos/{repo}"
    d = json.loads(get(api))
    org, project = repo.split("/")[:2]
    if "pulls/" in repo:
        assert d["merged"] and d["number"] == 2660
        return {"title": d["title"], "author_account": d["user"]["login"], "repository": f"{org}/{project}",
                "url": d["html_url"], "venue": "GitHub pull request", "number": d["number"],
                "revision": d["merge_commit_sha"], "merged_at": d["merged_at"], "metadata_url": api}
    assert d["sha"] == repo.rsplit("/", 1)[1]
    return {"title": project, "author_organization": org, "repository": f"{org}/{project}",
            "venue": "GitHub software revision", "url": d["html_url"], "revision": d["sha"],
            "committed_at": d["commit"]["committer"]["date"], "metadata_url": api}


def collect(source):
    key, typ, url = source
    if typ == "software":
        record = software(url)
    elif typ == "doi":
        record = doi_record(key, url)
    else:
        record = article(url)
    return key, record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--record", type=Path, help="write a new snapshot, refusing to overwrite an existing file")
    args = cli.parse_args()
    with ThreadPoolExecutor(max_workers=5) as pool:
        records = dict(pool.map(collect, SOURCES))
    out = json.dumps(records, ensure_ascii=False, indent=2) + "\n"
    if args.record:
        with args.record.open("x") as f:
            f.write(out)
        print(f"Recorded {len(records)} primary records.")
        return
    ref = (HERE / "sources.json").read_text()
    if ref != out:
        print("".join(difflib.unified_diff(ref.splitlines(True), out.splitlines(True))))
        raise SystemExit("Primary metadata differs from the archived record. Inspect before use.")
    print(f"Verified {len(records)} records and {len(SECONDARY_VERSIONS)} additional version comparisons.")


if __name__ == "__main__":
    main()
