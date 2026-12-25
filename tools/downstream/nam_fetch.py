"""Recover the Missouri (default) or Minnesota NAM projects from Zenodo 12750127.

The publisher gives the size and MD5 of the complete 7z. The byte offsets,
member sizes and CRCs below are from its solid-stream directory. SHA256 pins
our frozen partial download and reassembled inputs. It does not imply that
the full archive was downloaded. No code from the archive is executed here.
"""
import argparse
from hashlib import file_digest, sha256
import lzma
from pathlib import Path
from urllib.request import Request, urlopen
from zlib import crc32

URL = "https://zenodo.org/api/records/12750127/files/NAM_UMRB_SWAT+.7z/content"
ARCHIVE_SIZE = 5_748_310_558
MD5 = "2aee3bfd7d8abb45175bbcf24a9a3a4b"
OFFSET = 32 + 4_094_936_618  # second solid stream, starts with member 93
BLOCK = 8 * 1024**2
MEMBERS = [
    # HUC8, decoded bytes, CRC32, SHA256 for requested outputs
    ("07110003", 25141354, 3738376098, None),
    ("07110004", 52733616, 4050203284, None),
    ("07110005", 21324872, 2397413059, "cb0a93e700e84e59c8dbc1e3640da267d3b790a76abca2f656c1b4ebbfc75e00"),
    ("07110006", 29137085, 4080967500, "05aa22dff59653a7756d8ae954b434f25b2816226c262f3fdeadfbdbff24e908"),
    ("07110007", 20452936, 1727269649, None),
    ("07110008", 31754287, 3422851853, "ea3d2be7c061c740983b7b11024e7b9dcad4f162199d4f88173c661614b606a6"),
]
PILOT = [name for name, _, _, digest in MEMBERS if digest]
PARTS = [
    "c72985ef4af4ae125c7bddca417de24c1ae230cab6177532b81bde9dcadd7de1",
    "a05697429a96837333e3ca1034b55b07eb871032b671d934af8feab2c75a39ea",
    "5b88e3a50ac07dcfddda1a40d997cae9c5873df8913648f3980406c2f397dfcd",
    "e21617b11667a61d84961eec9c4bca726a8e3f542d883e8be58bc5d9c4c3ef8a",
    "10dfaca2a492007d181049645ca51442a77e287c1e635018a1e7de4b5d4d1bc5",
    "fc61e769ecc6b5da8b098dfaf14215e2e7f476032d5723ff8980bdc2413872e3",
    "077e619623d9daacf5567e0a94e3b9b4f63bc21afaf9f3e21c5d69edcfd6d823",
    "17ac7bbc1392e0447090f0aebfb14d984a3877a3dd313936b41c2c24dedcc817",
    "2d572e39565babaff9b3b86db1bcef3f89a16bce70ccb741cb807b7114bf60c7",
    "168f8fcd61a7cba43fad686b5bafed5e4724ea98a4954ee5adc37965bf5c2364",
    "a139c126c7a53d664664a67f8f5b971a2d5fdc35a77baa342697540d9d98b2e2",
    "f9d4701421cd4be33a6ebf0d8a62b8f30ab2ece0ed54758db3f33bb972860fe8",
    "2d9b16cc068b92bcdccc3051f7e44a4031c18dc6ae90eb2ac0811fccb9a2b5da",
    "b770f354e686c133a809e5fbb637ed3498850838af94e584ef156b45fdb2f9b9",
    "f447112b05b24cf72658b8d9a55ab1155d7a6539db59a368af966a9e47b5ab45",
    "926c2cb19b97e7495afb2926a7868d6b6d39393181bf82d18b233261dd2741ac",
    "ddefa6920eae4edb67a61a54952f6e82db51ab1149e45598430f71b1920c9459",
    "030118bb44b3602cd17f15abdc009236cd49262e4c2cee6f0bbc27126d3b3bb9",
    "bcc54c66d5112bc767e4ddf4f71942c3a73faa682fba877505a56cdb22971c67",
    "db67100969518d7f197e90bfd48fcd76a8761769ac56a83949f2ecce950dab28",
    "c474417e67975033427fa41a1084d69ca9aa363c57eaefd126296fd5b35f78c4",
]


# The first 7z stream includes 15 unrequested members before the last target.
# Check their CRCs too. The final target ends in block 0-070 (inclusive).
MN_MEMBERS = [
    ("07010101", 36245632, 2351835332, None),
    ("07010102", 20356657, 3166371936, None),
    ("07010103", 38296235, 1228607741, None),
    ("07010104", 35894665, 2920886825, None),
    ("07010105", 16923478, 2527039245, None),
    ("07010106", 39240482, 1729654534, None),
    ("07010107", 17090868, 2907510662, None),
    ("07010108", 22797332, 3589119841, None),
    ("07010201", 27899023, 683843381, None),
    ("07010202", 45129980, 4114419316, None),
    ("07010203", 44723308, 2923003516, None),
    ("07010204", 55002407, 2155689363, None),
    ("07010205", 33708321, 1470103737, None),
    ("07010206", 37061975, 1998370394, None),
    ("07010207", 33153021, 610541051, "af89f43184abc7c166e01fec0ade0a453eb3d343b2c6dcc2ad140f55e4a69997"),
    ("07020001", 51551746, 4241041560, None),
    ("07020002", 30941480, 1939473862, "15a709153689f5e4352d51c3a358e887a0f6d12ed83946e8d16b2fdd54c3244f"),
    ("07020003", 30479811, 3707325646, "622ca186901c35e33b5b6896e5914e5dd7164f9956fd1587764389280efbc0b0"),
]
MN_PILOT = [name for name, _, _, digest in MN_MEMBERS if digest]
MN_PARTS = [
    "0bf43b4a4ab1732139350f18771ba26451be3432fc0a36d7f1370c28ab490713",
    "10cf2bc0e91988f4ac98e806d9dac1c910f0d2391b361c5cb5686b450bd8d759",
    "dcc94ede06a4f6b15bfe8fd284b4f5f68a8915ef84607eee79b5ae0ab61827a6",
    "3b8c0bf7c5d4626d1388421b4e201ac037e7dd690a33fe6ecf65d42c4f159e6e",
    "69cf3ca41847c1034c29800b55a8a6526909293f9ffad5651581dbe0081cfebc",
    "1de91388afe477153753ee826136a7932a506b6cd55f74e997fdbe4af68dcdde",
    "3a4be7e916d8e0ab054b80260f0c0dc3c1d3721b5c5db92e99adfac2909782fc",
    "2bb08f1e24e3284e9ec5d8daa57cf2706960504df47aeaf13c2b15cf929feefa",
    "b4d24ce8f70a15a27d146b5a6eb128a8cc6b1cc07ce01a66ef90c7d4df690b7a",
    "1b746c6b7cc0345ebbfde3c2709a7545f9d09e991a2b11aea66584fd227d22be",
    "5c8044c981d18dd59eb7af0aec04b8ac17f7fa26bde2769ae9a757f8825003ba",
    "c4cce7288911e4fc0707a8ee307c9b678e5db2cab1a84f8bb4a9016ba8f1c45f",
    "71aa23681b33cf71173f937996cb2ab0603a55af1122485dd492c8090f1651b7",
    "17cf43c271bd55426935ca65e1406d9bd71ded93c564151a863e032c9057b039",
    "3542bccc5afe846ed360e6d658055eefe554a72aef34248c5a8090bbfb4e3b1b",
    "2caad10e781d542b06cc5318418cc6597e57523b97e5c0083cb45a8b6c89fc99",
    "b86254fe2c263ca98f7010c3dcbbedb334a07e2ceedc4265d11a7f4a7e02112e",
    "7a0405bf2e30e16b21222785711f164778be6439a29fd41998fd354b46c1ca34",
    "6c49c58cd108e7a722202ddf5535f506eb855deac4d2d089756b579574cd980d",
    "2fdf7e7466150bc99fffdcbc5837b5a2b9139309c70bf3f6c06926b65e76c029",
    "91446ba6e1e709427fd0ab513e11b547025a4278af9edd7a7fceee2853901c87",
    "335d2087d75e8a39d04a9f4da757cbe9b8b0247f7b7b1407225731ed437e5c4a",
    "15e96cb6732c398bbe9a61ce729d20f6b9d4622f13cd0b39ba96071f64e6aebe",
    "242271b45c0244a104e46776d719a17003813c6ff3be6d6dcecfa027dc689500",
    "5fa6c70bb68c33e11dc26b8181b4a43aca9978e704ed3e0cf24a1f4e99073e56",
    "585c1190bf7b46610b8fcb6100e17d30eb4a2630a9f0bc399e1fb78a08274f07",
    "c8d1be4104c1a0129c33b9da219a99cac8d4ce5d13425d6229c7807ff6b757cb",
    "a751ad68caa728293b195fda76eb313b2aed5b2cd523a2893f2136a3d4932f74",
    "a855b319cf6f9a94cfbb77cb17a31b968eee820b9ae8e7a732b88d83d8dc4547",
    "95d307e188232e3b26e24e4460889f3bad55177b0021fef722fd6764eca7d469",
    "f8afbf00802545c5c9ea585ecd333fc692cdc478179ff71dbddd58e966a6c415",
    "351b4791a34b22dd923cd7d8154b1252e4939e0a7ba26f75879b8e1aa2b89408",
    "c5134dcbb29ff417697ae76c5959763866ef89bc89bb5c5ee2ac80a0918e543d",
    "dd864fee77e72b77ff407f2f715a4ffcb45eee6f614bb3f7cb4ecb41e36f67f9",
    "0fabb64c623e1d76674443c054d141ffdf7cbc9a6f6a69d67a50726ea2724b10",
    "32dea3083075775dffd5570d5f6c11c0107cb0775f2c266ad8e7263035a081ed",
    "8411fbf7832708ebf0b0daa54b3b51903d321aee6e29a1516616d7e1638bc221",
    "870e50c792950ff6dd85a23048e149e640f5bd7100a96bcfc45f5897dd693aa2",
    "81541d363adb1aa64a0e4a24f7fb5af20fb4d6c9915e0a51dc7f56eb28776c14",
    "3a0798848cc0aff37d18cec7e7e33f69de6a831064071cb9bce08c5964866d70",
    "3b06d16513d9bf19e5164a4677e70d30bb80970352d46487f747eff6612aab98",
    "b9dff36640c07b65caae2d0d4411099dc023e873f2d83427f668d85d5a4c17d1",
    "0f56da403135f41f608283ef462967f595d799730e4a6bffded4e38953413497",
    "4d887bbd3d4d8119d4fa387d4a8c7ccf32e7f7504ef5a1a1faec74a94ce13687",
    "066b538683e5cfa8ce98460b278fdab4649196a9a02745322e4e49eb6304cc73",
    "36e8225e1d7ca4cf5992400fbacaa7fe58a621c6cd0d5ddec82329fd48ae9b36",
    "21926ecaf02e42b84878956c6b793df88377569fe2127e9466737ce56ad5b533",
    "7ab8a74252ec24cdf3f828ff4b7ec055a5d055d181360a070b23c6bc634efdc9",
    "5264250b364d9ec81c8051836e15f6663803989dc40d476d9cdb2f4d81c2d460",
    "32d52a73853694420ca79790efe1f2b993b57aee92079d757874c64119eec94f",
    "c766ff5856b9c8285ad8e97aaef8e950e118610b404c1379b9b8f848b99beb44",
    "61db42048d1f21bb6d096adee7f203fe76a63d17a2b1e6c89a54808084fbf075",
    "d10f408af4bb91bca4c9b0bff059829ef7ed4254e373d526adcf1e3dbf367fb3",
    "53a97e3416824d57d0da82926a4c15fd870456ce9cb52839f798831c42439e0f",
    "3d53cdb556ecd1eefb0e8cb92d638490964cb679576c2c02da1e80e65c86a19e",
    "75e5fcec337996c01fddc5c0e1a2e1e6309ef96a9749e6f4c77f5a476bdd3fbe",
    "1eb314d520de4976ac4100f728be55101d505288fa61b37a621bfe06aed87bbe",
    "870a50627f150c36a4868098a0d62636769246cd53a89ecf371b2e4c261f4daf",
    "f79ef5c119002b761588d096313a8377fe9cc472573fee7091454ab3de0a704e",
    "4a39bc6f34973bf0af18040413463b5e81feb57714750696182fdd0fe4c51527",
    "59f88ca128921a50993709c5e8535943184ae62d919bb21c641cbc6a25078947",
    "3ec6e7604a45ea0983f6c0a1ac2c9ed8b1272d550a3513d230f76c3d98d2fef7",
    "363a04980ca2e08b118903bf40153643ba25eb1248755076902ebec59b852cac",
    "7c61225a9bf7452d98b8eb63d836a8449cf5067820c25c9f2128766a063ee328",
    "5e7e1841c17a9237763d5c032043feadb31118e75244e1a0ffd058a24cfc19fe",
    "58188705af93b1fed315fed7324aeac9f956d1f681604a943bf27ea7c3d4d7bb",
    "e7b2e7deb48dbb1c42c62688b28108624207b06e51f3a4bf7b4b093a8c84076c",
    "31b55aa4c9f353e2609c15e64f3504e80da68ac6c62e3dd4f07187b1c67cf65d",
    "099fe3c754405eec8ec9071849d2a4f47a4e186d2a294e2815110bfc5cedd60e",
    "e245d15e9ef88cf7213258949ca90a09691ecaaf41666409c146aa4dad9b24a3",
    "3e9289077bd85d8cadde442ce7781cd68e2ac56d82133a59bee42bfa04bc44dd",
]


def blocks(work, archive, offline, *, stream, offset, digests):
    if archive is not None:
        with archive.open("rb") as src:
            if archive.stat().st_size != ARCHIVE_SIZE or file_digest(src, "md5").hexdigest() != MD5:
                raise ValueError("Complete archive differs from Zenodo record 12750127")
            src.seek(offset)
            for i, digest in enumerate(digests):
                data = src.read(BLOCK)
                if sha256(data).hexdigest() != digest:
                    raise ValueError(f"Invalid archive block {stream}-{i:03}")
                yield data
        return
    parts = work / "parts"
    if not offline:
        parts.mkdir(parents=True, exist_ok=True)
    for i, digest in enumerate(digests):
        file = parts / f"{stream}-{i:03}.bin"
        if file.is_file() and file.stat().st_size == BLOCK:
            data = file.read_bytes()
            if sha256(data).hexdigest() == digest:
                yield data
                continue
        if offline:
            raise ValueError(f"Missing or damaged cached block {i}")
        start = offset + i * BLOCK
        span = f"{start}-{start + BLOCK - 1}"
        request = Request(URL, headers={"Range": "bytes=" + span, "Accept-Encoding": "identity"})
        with urlopen(request, timeout=160) as response:
            if (response.status != 206
                    or response.headers.get("Content-Range") != f"bytes {span}/{ARCHIVE_SIZE}"):
                raise ValueError("Server did not return the requested byte range")
            data = response.read(BLOCK + 1)
        if len(data) != BLOCK or sha256(data).hexdigest() != digest:
            raise ValueError(f"Invalid downloaded block {i}")
        file.write_bytes(data)
        yield data


def recover(work, sites=None, archive=None, offline=False, *, region="mo", verify_only=False):
    if region == "mo":
        members, digests, stream, offset, skip = MEMBERS, PARTS, 1, OFFSET, 0
    elif region == "mn":
        # Block 0-000 is pinned including the 32-byte 7z signature header.
        # Only the following bytes belong to the raw LZMA2 stream.
        members, digests, stream, offset, skip = MN_MEMBERS, MN_PARTS, 0, 0, 32
    else:
        raise ValueError(f"Unknown NAM region {region}")
    allowed = {name for name, _, _, digest in members if digest}
    todo = allowed.copy() if sites is None else set(sites)
    if not todo or todo.difference(allowed):
        raise ValueError(f"Choose one or more pilot HUC8s for {region}")
    basins = work / "basins"
    if not verify_only:
        basins.mkdir(parents=True, exist_ok=True)
    decoder = lzma.LZMADecompressor(
        format=lzma.FORMAT_RAW, filters=[dict(id=lzma.FILTER_LZMA2, dict_size=2**24)])
    incoming = blocks(work, archive, offline or verify_only, stream=stream, offset=offset, digests=digests)
    buf = bytearray()
    for name, size, crc, digest in members:
        while len(buf) < size:
            data = next(incoming, None)
            if not data:
                raise ValueError("Incomplete NAM stream")
            buf.extend(decoder.decompress(data[skip:]))
            skip = 0
        current = buf[:size]
        del buf[:size]
        if crc32(current) != crc:
            raise ValueError(f"CRC mismatch for {name}")
        if name in todo:
            if sha256(current).hexdigest() != digest:
                raise ValueError(f"SHA256 mismatch for {name}")
            target = basins / f"{name}.zip"
            if verify_only or target.exists():
                if target.read_bytes() != current:
                    raise FileExistsError(f"Different archive already at {target}")
            else:
                with target.open("xb") as out:
                    out.write(current)
            print(name, size, digest, flush=True)
            todo.remove(name)
            if not todo:
                return


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="Use the complete original .7z instead of ranges")
    parser.add_argument("--offline", action="store_true", help="Require cached parts or local archive")
    parser.add_argument("--verify-only", action="store_true",
                        help="Compare existing ZIPs offline without writing files")
    parser.add_argument("--region", choices=("mo", "mn"), default="mo",
                        help="Missouri (default) or Minnesota")
    parser.add_argument("--huc", nargs="+", choices=PILOT + MN_PILOT,
                        help="Extract only these HUC8s from the selected region")
    args = parser.parse_args(argv)
    allowed = PILOT if args.region == "mo" else MN_PILOT
    if args.huc and set(args.huc).difference(allowed):
        parser.error(f"--region {args.region} supports only {', '.join(allowed)}")
    recover(args.work, args.huc, args.archive, args.offline,
            region=args.region, verify_only=args.verify_only)


if __name__ == "__main__":
    main()
