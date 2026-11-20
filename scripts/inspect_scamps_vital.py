import urllib.request
import re
import sys
import json

def inspect_url(fid, is_folder=True):
    if is_folder:
        url = f"https://drive.google.com/drive/folders/{fid}"
    else:
        url = f"https://drive.google.com/file/d/{fid}/view"
    
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            html = resp.read().decode('utf-8', errors='ignore')
            m_title = re.search(r'<title>([^<]+)</title>', html)
            page_title = m_title.group(1).strip() if m_title else "No title"
            
            # Find file names ending in .zip, .tar, .7z, .csv, .mp4, .mat
            pattern = re.compile(r'\"([a-zA-Z0-9_\-\. ]+\.(?:zip|tar|gz|mp4|avi|csv|npy|7z|rar))\"', re.IGNORECASE)
            matches = set(pattern.findall(html))
            
            # Find folder names or subfolder IDs
            subfolders = set(re.findall(r'data-id=\"([a-zA-Z0-9_-]{20,})\"', html))
            
            return {
                "id": fid,
                "url": url,
                "page_title": page_title,
                "files_found": list(matches)[:20],
                "total_files_matched": len(matches),
                "subfolders_count": len(subfolders),
            }
    except Exception as e:
        return {"id": fid, "error": str(e)}

print("=== INSPECTING SCAMPS & VITALVIDEOS DRIVE LINKS ===")
links = [
    ("SCAMPS 600GB (as file)", "17rxxKbmEnxQMCFL6VzFjwnEBEAyPw4Ey", False),
    ("SCAMPS 600GB (as folder)", "17rxxKbmEnxQMCFL6VzFjwnEBEAyPw4Ey", True),
    ("MCD/VitalVideos (as folder)", "1ch7Tx35X0p_sbOOvUJ8sr8NGQJYOerUy", True),
    ("MCD/VitalVideos (as file)", "1ch7Tx35X0p_sbOOvUJ8sr8NGQJYOerUy", False),
    ("Organizer Normal", "1ENmBeoFWxP4brttR7QVWxLZbMUP1gJiG", True),
]

for label, fid, is_folder in links:
    res = inspect_url(fid, is_folder)
    print(f"\n--- {label} ---")
    for k, v in res.items():
        print(f"  {k}: {v}")
