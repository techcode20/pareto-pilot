"""Copy the Vite build into streamlit_components/pareto_app and inject the
Streamlit custom-component protocol script (componentReady + frame height)
into the copied index.html.

Usage (from repo root):
    python -m pip install -r requirements.txt   # not needed for this step
    npm --prefix frontend run build
    python frontend/embed_streamlit.py

Re-run after every frontend build so the Streamlit embed stays byte-identical
to the localhost app. The React app itself is unchanged; local mode is
activated by the /component/ path (see frontend/src/lib/api.js).
"""
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parent.parent
DIST = ROOT / "frontend" / "dist"
DEST = ROOT / "streamlit_components" / "pareto_app"

PROTOCOL = """
<script>
  // Streamlit custom-component protocol: announce readiness and report
  // frame height so Streamlit sizes the iframe to the app content.
  function __ppHeight() {
    window.parent.postMessage({
      isStreamlitMessage: true, type: "streamlit:setFrameHeight",
      height: document.documentElement.scrollHeight,
    }, "*");
  }
  window.parent.postMessage(
    { isStreamlitMessage: true, type: "streamlit:componentReady", apiVersion: 1 }, "*");
  window.addEventListener("load", __ppHeight);
  if (window.ResizeObserver) new ResizeObserver(__ppHeight).observe(document.body);
  setTimeout(__ppHeight, 400);
  setTimeout(__ppHeight, 1200);
</script>
"""


def main() -> None:
    if not DIST.exists():
        raise SystemExit(f"Missing {DIST} — run: npm --prefix frontend run build")
    if DEST.exists():
        shutil.rmtree(DEST)
    shutil.copytree(DIST, DEST)
    index = DEST / "index.html"
    html = index.read_text(encoding="utf-8")
    if "streamlit:componentReady" not in html:
        html = html.replace("</body>", PROTOCOL + "</body>", 1)
        index.write_text(html, encoding="utf-8")
    files = [str(p.relative_to(DEST)) for p in DEST.rglob("*") if p.is_file()]
    print(f"embedded {len(files)} files into {DEST}: {files}")


if __name__ == "__main__":
    main()
