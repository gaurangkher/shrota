"""Written raga knowledge for the 30 HMD classes, fixed before any result was seen.

Teaching summaries, not definitive grammar. Sources: tanarang.com and ragajunglism.org pages for each raga
(see also shrota/grammar_profiles.py). Thaat follows the usual Bhatkhande assignment; several are debated.
Anga groups are a working choice for this experiment and need expert review.
Swaras: S r R g G m M P d D n N. Phrases are octave-folded.
"""
NOTES = "SrRgGmMPdDnN"
THAAT = dict(Bilawal="SRGmPDN", Kalyan="SRGMPDN", Khamaj="SRGmPDn", Bhairav="SrGmPdN", Poorvi="SrGMPdN",
             Marwa="SrGMPDN", Kafi="SRgmPDn", Asavari="SRgmPdn", Bhairavi="SrgmPdn", Todi="SrgMPdN")
# raga: (scale, aroha, avaroha, thaat, anga, phrases)
RAGAS = {
    "Abhogi": ("SRgmD", "SRgmD", "DmgRS", "Kafi", "Kanada", "SRDS RgmDS mgmR"),
    "Ahir Bhairav": ("SrGmPDn", "SrGmPDn", "nDPmGrS", "Bhairav", "Bhairav", "DnrS SnDP GmrS"),
    "Alhaiya Bilawal": ("SRGmPDnN", "SRGPDN", "NDnPmGRS", "Bilawal", "Bilawal", "DnDP GPDN PmGR GRGP"),
    "Bageshri": ("SRgmPDn", "SRgmDn", "nDPmgRS", "Kafi", "Bageshri", "mDnD mgRS DnSgm"),
    "Bairagi": ("SrmPn", "SrmPn", "nPmrS", "Bhairav", "Bhairav", "mPnPmr rPmrS"),
    "Basant": ("SrGmMPdN", "SGMdN", "NdPMGmrS", "Poorvi", "Basant", "MdS NdP PMGMG MGrS"),
    "Bhairav": ("SrGmPdN", "SrGmPdN", "NdPmGrS", "Bhairav", "Bhairav", "GmdP GmrS"),
    "Bhoopali": ("SRGPD", "SRGPD", "DPGRS", "Kalyan", "Kalyan", "PGRG SDPG"),
    "Bihag": ("SRGmMPDN", "SGmPN", "NDPMGmRS", "Bilawal", "Bihag", "PMGmG NSG"),
    "Bilaskhani Todi": ("SrgmPdn", "SrgPd", "ndPmgrS", "Bhairavi", "Todi", "Pdnd dmgr rgrS"),
    "Darbari Kanada": ("SRgmPdn", "SRgmPdn", "dnPmgRS", "Asavari", "Kanada", "mPdnP gmRS"),
    "Desh": ("SRGmPDnN", "SRmPN", "nDPmGRS", "Khamaj", "Khamaj", "RmPN SRnDP DmGR"),
    "Gaud Malhar": ("SRGmPDnN", "SRGmPDN", "DnPGmRS", "Khamaj", "Malhar", "RGmGmRP mPDNS SDnDP GPmG"),
    "Hamsadhwani": ("SRGPN", "SRGPN", "NPGRS", "Bilawal", "Hamsadhwani", "PNPG GPGRS"),
    "Jog": ("SgGmPn", "SGmPn", "nPmgS", "Khamaj", "Jog", "GmPnP GmgS"),
    "Kedar": ("SRGmMPDN", "SmMPDN", "NDPMmRS", "Kalyan", "Kedar", "MPDPm SRS"),
    "Khamaj": ("SRGmPDnN", "SGmPDN", "nDPmGRS", "Khamaj", "Khamaj", "PSNS mPmG GmnDP"),
    "Lalit": ("SrGmMdN", "NrGmMdN", "NdMmGrS", "Poorvi", "Basant", "GmMm GMGrS"),
    "Madhukauns": ("SgMPn", "SgMPn", "nPMgS", "Todi", "Kauns", "nSgS nSgMP"),
    "Madhuvanti": ("SRgMPDN", "SgMPN", "NDPMgRS", "Todi", "Madhuvanti", "SMgMP MgSRS"),
    "Malkauns": ("Sgmdn", "Sgmdn", "ndmgS", "Bhairavi", "Kauns", "dnSgm gmndm"),
    "Maru Bihag": ("SRGmMPDN", "SmGMPN", "NDPMGRS", "Kalyan", "Bihag", "NSGMPMG SmGP MGRS"),
    "Marwa": ("SrGMDN", "SrGMDN", "NDMGrS", "Marwa", "Marwa", "rGMD DMGr"),
    "Miyan Malhar": ("SRgmPDnN", "SRmPnDN", "nPmgRS", "Kafi", "Malhar", "nDNS mRP gmRS"),
    "Puriya Dhanashree": ("SrGMPdN", "NrGMPdS", "NdPMGrS", "Poorvi", "Marwa", "NrGMP PMGMrG MdNS"),
    "Rageshri": ("SRGmDn", "SGmDn", "nDmGRS", "Khamaj", "Bageshri", "GmDnDm GmRS"),
    "Shree": ("SrGMPdN", "SrMPN", "NdPMGrS", "Poorvi", "Shree", "SNr rrP MPNSr rNdP MGr GrS"),
    "Shuddh Sarang": ("SRmMPDN", "SRMPN", "NDPMmRS", "Kalyan", "Sarang", "RMPmR NDSNRS"),
    "Todi": ("SrgMPdN", "SrgMdN", "NdPMgrS", "Todi", "Todi", "NSrg Mrg"),
    "Yaman Kalyan": ("SRGmMPDN", "NRGMDN", "NDPMGmRS", "Kalyan", "Kalyan", "NRG PMGRS GmGRS"),
}


def pcs(text):
    return [NOTES.index(c) for c in text]
