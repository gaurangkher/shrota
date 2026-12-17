"""Sourced pedagogical Hindustani grammar profiles; not exhaustive prescriptions.

Notation: S r R g G m M P d D n N, apostrophe after note indicates upper octave; comma after note indicates lower octave. Forms refer to the cited teaching tradition.
"""
from .melody import NOTES

def profile(slug,aroha,avaroha,vadi,samvadi,nyas,pakad,oscillation=(),notes=""):
    return dict(source="https://tanarang.com/raag-"+slug+"/",aroha=aroha,avaroha=avaroha,
                vadi=vadi,samvadi=samvadi,nyas=nyas,pakad=pakad,oscillation=list(oscillation),notes=notes)

PROFILES={
 "Yaman":profile("yaman","N,RGMPDNS'","S'NDPMGRS","G","N","SGNP",["N, R G","M G R S"],notes="Tivra Ma; lower Ni to Re/Ga is an important family gesture."),
 "Bhairav":profile("bhairav","SrGmPdNS'","S'NdPmGrS","d","r","SmPdr",["G m d P","G m r S"],"rd","Komal Re and Dha often oscillate."),
 "Bhairavi":profile("bhairavi","SrgmPdnS'","S'ndPmgrS","m","S","SmP",["g S r S","d m d n S'"],notes="Strict form; mishra performance can introduce other degrees."),
 "Malkauns":profile("malkauns","SgmdnS'","S'ndmgS","m","S","Sgm",["d, n, S g m","g m n d m"]),
 "Darbari Kanada":profile("darbari-kanada","SRgmPdnS'","S'dnPmPgmRS","R","P","SRP",["m P d n P","g m R S"],"gd","Kanada descent with oscillatory Ga and Dha; not exclusive to Darbari."),
 "Bhoopali":profile("bhoopali","SRGPDS'","S'DPGRS","G","D","SRGP",["P G R G","S' D P G"],notes="Ga prominence; avoid resting on Dha in this interpretation."),
 "Deshkar":profile("deshkar","SRGPDS'","S'DPDGPGRS","D","G","PDS",["P D G P","S' D P"],notes="Dha prominent and upper-register emphasis; same swaras as Bhoopali."),
 "Bairagi":profile("bairagi","SrmPnS'","S'nPmrS","m","S","SrmP",["m P n P m r","r P m r S"]),
 "Bageshri":profile("bageshree","SRgmDnS'","S'nDmPDmgRS","m","S","SmDg",["m D n D","m g R S"],notes="Some traditions omit Re in ascent; avoid treating its presence as mandatory."),
 "Rageshri":profile("rageshree","SGmDnS'","S'nDmGmRS","G","n","GmD",["G m D n D m","G m R S"],notes="Komal Ni prevalent; occasional shuddha Ni in some versions."),
 "Bihag":profile("bihag","SGmPNS'","S'NDPMGmGRS","G","N","SGPN",["P M G m G","N, S G"],notes="Both Ma; Re and Dha generally not resting tones."),
 "Madhuvanti":profile("madhuvanti","N,SgMPNS'","S'NDPMgMgRS","P","S","SgPNR",["S M g M P","M g S R S"]),
 "Khamaj":profile("khamaj","SGmPDNS'","S'nDPmGRGS","G","N","SmPG",["P S' N S'","m P m G"],notes="Different Ni in ascent and descent, with variants in light music."),
 "Kedar":profile("kedar","SMPDNS'","S'NDPMPDPmmRS","m","S","SmP",["M P D P m","S R S"],notes="Shuddha Ma prominent; Ga can be a fleeting touch in some renderings."),
 "Todi":profile("todi","SrgMPdNS'","S'NdPMgrS","d","g","Sgd",["N, S r g","M r g"],notes="Re-Ga glides; Pa often weak."),
 "Marwa":profile("marwa","SD,N,rGMDNS'","S'NDMGrS","r","D","rD",["r G M D","D M G r"],notes="Re and Dha emphasized, Pa absent; Sa sometimes bypassed."),
 "Hamsadhwani":profile("hansdhwani","SRGPNS'","S'NPGRS","S","P","GPN",["P N P G","G P G R S"]),
 "Jog":profile("jog","SGmPnS'","S'nPmgS","m","S","GmP",["G m P n P","G m g S"],notes="Both Ga, with contrasting directional use."),
 "Bilaskhani Todi":profile("bilaskhani-todi","SrgPdS'","S'r'ndPPdndmgrrgrS","d","g","SgPd",["P d n d","d m g r"],notes="Pa a resting tone, often bypassed in descending motion."),
 "Lalit":profile("lalit","N,rGMdNS'","S'NdMdMmGMGrS","m","S","SGm",["G m M m","G M G r S"],notes="Juxtaposed Ma variants; no Pa."),
 "Adana":profile("adana-2","SRmPdnS'","S'dnPmPgmRS","S","P","PnSR",["S' d n S'","g m R S"],notes="Upper-register Kanada form, lighter oscillation than Darbari."),
 "Desh":profile("des","SRmPNS'","S'nDPDmGRGN,S","R","P","RPNS",["R m P N","S' R' n D P"] )
}

def offsets(phrase):
    return tuple(NOTES.index(s[0])+12*(1 if s.endswith("'") else -1 if s.endswith(",") else 0) for s in phrase.split())

def evidence(m,measurements):
    """Report positive indicators, not sanctions for missing teaching phrases."""
    from .raga_grammar import pattern_hits
    rows=[]
    for name,p in PROFILES.items():
        hits=[]
        for motif in p["pakad"]:
            for h in pattern_hits(m["notes"],offsets(motif)):
                hits.append(dict(h,pattern=motif))
        treatment=measurements.get("swara_treatment",{})
        # Rest candidates require a measured pitched termination and gap.
        rests=sum(treatment.get(s,{}).get("rest_candidates",0) for s in p["nyas"])
        osc=sum(treatment.get(s,{}).get("ornaments",{}).get("andolan_like",0) for s in p["oscillation"])
        total=sum(v.get("rest_candidates",0) for v in treatment.values())
        exposure=sum(v.get("nearest_pitch_seconds",0) for v in treatment.values())
        emphasis={key:round(treatment.get(p[key],{}).get("nearest_pitch_seconds",0)/exposure,4) if exposure else None for key in ("vadi","samvadi")}
        rows.append(dict(name=name,profile=p,emphasis_fractions=emphasis,matched_motifs=sorted({h["pattern"] for h in hits}),
                         phrase_hits=len(hits),examples=hits[:10],nyas_proxy_matches=rests,total_rest_proxies=total,
                         oscillation_like_matches=osc,confirmed=False))
    return rows
