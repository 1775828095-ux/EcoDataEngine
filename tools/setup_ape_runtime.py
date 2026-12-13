"""Fetch verified portable APE and Java into the untracked platform runtime."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256, sha512
import json
from pathlib import Path
import shutil
from urllib.request import urlopen
import zipfile

root = Path(__file__).resolve().parents[1] / "runtime" / "ape"
root.mkdir(parents=True, exist_ok=True)

def read(url):
    with urlopen(url, timeout=35) as response:
        return response.read()

def download(url, path):
    if not path.exists():
        staged = path.with_suffix(path.suffix + ".partial")
        with urlopen(url, timeout=45) as response, staged.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        staged.replace(path)
    return path.read_bytes()

def java():
    name = "OpenJDK21U-jre_x64_windows_hotspot_21.0.8_9.zip"
    published = "https://github.com/adoptium/temurin21-binaries/releases/download/jdk-21.0.8%2B9/"
    mirror = "https://ftp.uni-erlangen.de/eclipse/temurin-compliance/temurin/21/jdk-21.0.8%2B9/"
    try:
        checksum = read(published+name+".sha256.txt").decode().split()[0]
        data = download(published+name, root/name)
    except OSError:
        checksum = read(mirror+name+".sha256.txt").decode().split()[0]
        data = download(mirror+name, root/name)
    assert sha256(data).hexdigest() == checksum
    path = root/name
    with zipfile.ZipFile(path) as archive:
        archive.extractall(root)
    executable, = root.glob("jdk-*/bin/java.exe")
    return dict(path=str(executable.resolve()), sha256=checksum, version=name)

def ape():
    url = "https://repo.maven.apache.org/maven2/org/workflomics/APE/2.6.0/APE-2.6.0-executable.jar"
    path = root / url.rsplit("/",1)[1]
    checksum = read(url+".sha1").decode().strip().split()[0]
    from hashlib import sha1
    data = download(url,path)
    assert sha1(data).hexdigest() == checksum
    return dict(path=str(path.resolve()), sha256=sha256(data).hexdigest(), source=url)

with ThreadPoolExecutor(2) as pool:
    jre=pool.submit(java)
    jar=pool.submit(ape)
    result = {"java":jre.result(),"ape":jar.result()}
(root/"runtime.json").write_text(json.dumps(result,indent=2),encoding="utf8")
print(result)
