"""Bootstrap clusters for OOD-real twins (TUM RGB-D, ETH3D SLAM): several recordings show the same physical scene
(ETH3D: einstein1/2, einsteinflashlight, einsteingloballightchanges1-3; TUM: structure_texture far/near, ...), so
confidence intervals resample SCENES, not recordings (OOD v2 report, 21 Oct). Rule: ETH3D names lose their trailing
recording number; then the aliases below merge variants of one scene. CLUSTER = "sequence" restores the recording-level
bootstrap (the earlier pre-registered level), for reporting both."""
import re

CLUSTER = "scene"
ALIAS = {"tum-fr1-desk2": "tum-fr1-desk", "tum-fr2-flowerbrown": "tum-fr2-flower",
         "tum-fr3-snf": "tum-fr3-structure_notexture", "tum-fr3-snn": "tum-fr3-structure_notexture",
         "tum-fr3-stf": "tum-fr3-structure_texture", "tum-fr3-stn": "tum-fr3-structure_texture",
         "eth-deskchanging": "eth-desk", "eth-sofashake": "eth-sofa", "eth-einsteinflashlight": "eth-einstein",
         "eth-einsteingloballightchanges": "eth-einstein", "eth-mannequinface": "eth-mannequin", "eth-mannequinhead": "eth-mannequin"}


def ood_scene(seq):
    """'eth-einstein2' -> 'eth-einstein'; 'tum-fr3-stn' -> 'tum-fr3-structure_texture'; recording name if CLUSTER == 'sequence'."""
    if CLUSTER == "sequence":
        return seq
    if seq.startswith("eth-"):
        seq = re.sub(r"\d+$", "", seq)
    return ALIAS.get(seq, seq)
