"""Hindustani swara inventories, not complete grammar or a universal taxonomy.

Optional/occasional degrees are included; inventories do not encode aroha,
avaroha, emphasis or gharana variants. Sources document the individual forms.
"""
from pathlib import Path
import json

_BASE = "https://ragajunglism.org/ragas/"
# name: (swara inventory, source page)
_PROFILES = {
    "Abhogi": ("SRgmD", "abhogi"),
    "Alhaiya Bilawal": ("SRGmPDnN", "alhaiya-bilawal"),
    "Bairagi": ("SrmPn", "bairagi"),
    "Basant": ("SrGMPdN", "basant"),
    "Bilaskhani Todi": ("SrgmPdn", "https://tanarang.com/raag-bilaskhani-todi/"),
    "Bhoopali": ("SRGPD", "bhupali"),
    "Deshkar": ("SRGPD", "deshkar"),
    "Gaud Malhar": ("SRGmPDnN", "gaud-malhar"),
    "Hamsadhwani": ("SRGPN", "https://tanarang.com/raag-hansdhwani/"),
    "Jog": ("SgGmPn", "jog"),
    "Kedar": ("SRmMPDN", "kedar"),
    "Lalit": ("SrGmMdN", "lalit"),
    "Madhukauns": ("SgMPn", "madhukauns"),
    "Madhuvanti": ("SRgMPDN", "madhuvanti"),
    "Maru Bihag": ("SRGmMPDN", "maru-bihag"),
    "Marwa": ("SrGMDN", "marwa"),
    "Miyan Malhar": ("SRgmPDnN", "miyan-ki-malhar"),
    "Puriya Dhanashree": ("SrGMPdN", "puriya-dhanashree"),
    "Rageshri": ("SRGmDn", "rageshri"),
    "Shree": ("SrGMPdN", "shree"),
    "Shuddh Sarang": ("SRmMPDN", "shuddha-sarang"),
    "Todi": ("SrgMPdN", "todi"),
    "Yaman Kalyan": ("SRGmMPDN", "yaman"),
    "Puriya": ("SrGMDN", "puriya"),
    "Sohini": ("SrGMDN", "sohini"),
    "Brindavani Sarang": ("SRmPnN", "brindavani-sarang"),
    "Bhimpalasi": ("SRgmPDn", "bhimpalasi"),
    "Charukeshi": ("SRGmPdn", "charukeshi"),
    "Kirwani": ("SRgmPdN", "kirwani"),
    "Chandrakauns": ("SgmdN", "chandrakauns"),
    "Kalavati": ("SGPDn", "kalavati"),
    "Shuddha Kalyan": ("SRGMPDN", "shuddha-kalyan"),
    "Hindol": ("SGMDN", "hindol"),
    "Multani": ("SrgMPdN", "multani"),
}
SCALES = {name: scale for name, (scale, _) in _PROFILES.items()}
SOURCES = {name: slug if slug.startswith("https://") else _BASE+slug+"/"
           for name, (_, slug) in _PROFILES.items()}
# Short sourced anchors, deliberately not a complete pakad library.
PHRASES = {
    "Alhaiya Bilawal": [(9,10,9,7)],
    "Yaman Kalyan": [(4,5,4), (5,4,2,0)],
}

def extend_catalog(path):
    """Explicit process-local extension: JSON entries with name, scale, source,
    optional phrase offsets. Reject collisions so existing profiles stay intact."""
    from .melody import SCALES as scales, PHRASES as phrases, NOTES
    from .musical import SOURCES as sources
    entries = json.loads(Path(path).read_text())
    if not isinstance(entries, list):
        raise ValueError("Raga catalogue must be a list")
    staged = {}
    for row in entries:
        if not isinstance(row, dict):
            raise ValueError("Invalid raga catalogue entry")
        name, scale, source = (row.get(k) for k in ("name","scale","source"))
        if not isinstance(name,str) or not name.strip() or name in scales or name in staged:
            raise ValueError("Raga name missing or already registered")
        if not isinstance(scale,str) or not scale.startswith("S") or len(set(scale))!=len(scale) or not set(scale)<=set(NOTES):
            raise ValueError(f"Invalid swara inventory for {name}")
        if not isinstance(source,str) or not source.startswith("https://"):
            raise ValueError(f"Missing source URL for {name}")
        patterns=row.get("phrases",[])
        if not isinstance(patterns,list) or any(not isinstance(p,list) or not 3<=len(p)<=20 or
            any(type(n) is not int or not -36<=n<=36 or NOTES[n%12] not in scale for n in p) for p in patterns):
            raise ValueError(f"Invalid phrase anchors for {name}")
        staged[name]=(scale,source,[tuple(p) for p in patterns])
    for name,(scale,source,patterns) in staged.items():
        scales[name]=scale
        sources[name]=source
        if patterns:phrases[name]=patterns
