import os

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Visual Assets Comparison</title>
    <style>
        body { font-family: -apple-system, sans-serif; background: #0D1117; color: #E6EDF3; margin: 0; padding: 20px; }
        .container { display: flex; flex-direction: column; gap: 40px; max-width: 1200px; margin: 0 auto; }
        .row { display: flex; gap: 20px; background: #161B22; padding: 20px; border-radius: 8px; border: 1px solid #30363D; }
        .col { flex: 1; display: flex; flex-direction: column; align-items: center; }
        .col h3 { margin-top: 0; color: #A371F7; }
        .col img { max-width: 100%; height: auto; border: 1px solid #30363D; border-radius: 4px; }
        .filename { font-family: monospace; font-size: 14px; margin-top: 10px; color: #8B949E; }
    </style>
</head>
<body>
    <h1 style="text-align:center;">Visual Assets Comparison</h1>
    <p style="text-align:center; color:#8B949E;">Left: Old GitHub Assets | Right: New Styled Assets</p>
    <div class="container">
        {content}
    </div>
</body>
</html>
"""

import glob

ASSETS_OLD = "docs/assets_old"
ASSETS_NEW = "docs/assets"

files_to_compare = [os.path.basename(f) for f in glob.glob("docs/assets_old/*_ru.png")]
files_to_compare.sort()

content = ""
for f in files_to_compare:
    old_path = f"assets_old/{f}"
    new_path = f"assets/{f}"
    
    old_exists = os.path.exists(os.path.join("docs", "assets_old", f))
    new_exists = os.path.exists(os.path.join("docs", "assets", f))
    
    content += f"""
    <div class="row">
        <div class="col">
            <h3>Old Version</h3>
            {"<img src='" + old_path + "'>" if old_exists else "<p>Not found</p>"}
            <div class="filename">{f}</div>
        </div>
        <div class="col">
            <h3>New Version</h3>
            {"<img src='" + new_path + "'>" if new_exists else "<p>Not found</p>"}
            <div class="filename">{f}</div>
        </div>
    </div>
    """

with open("docs/compare.html", "w", encoding="utf-8") as f:
    f.write(HTML_TEMPLATE.replace("{content}", content))

print("Created docs/compare.html")
