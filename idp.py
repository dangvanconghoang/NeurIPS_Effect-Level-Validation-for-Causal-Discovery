import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from pag_utils import (
    get_induced_pag, get_poss_ancestors, get_poss_descendants,
    get_bucket_list, get_pc_component_a, get_region
)


class IDPResult:

    def __init__(self, identified: bool, query: str,
                 qop: Optional[Dict] = None, qexpr: Optional[Dict] = None):
        self.id = identified
        self.query = query
        self.Qop = qop if qop else {}
        self.Qexpr = qexpr if qexpr else {}

    def __repr__(self):
        return f"IDPResult(id={self.id}, query='{self.query}')"


def idp(amat: np.ndarray, x: List[str], y: List[str],
        all_names: List[str], verbose: bool = False) -> IDPResult:

    QExprList = {}
    QOpList = {}

    def identify(c: List[str], t: List[str]):
        nonlocal QExprList, QOpList

        if verbose:
            print(f"#### Computing Q[{','.join(c)}], from Q[{','.join(t)}]")

        vnames = all_names
        intervset = [v for v in vnames if v not in c]
        intervset_str = "obs"
        Pinterv = "P"
        if len(intervset) > 0:
            intervset_str = ",".join(intervset)
            Pinterv = f"P_{{{intervset_str}}}"

        if len(c) == 0:
            if verbose:
                print("Returning 1")
            QExprList[intervset_str] = "1"
            QOpList[intervset_str] = 1
            return

        t_minus_c = [v for v in t if v not in c]
        if len(t_minus_c) == 0:
            if verbose:
                print("Returning Q[C] = Q[T]")
            if intervset_str not in QExprList:
                QExprList[intervset_str] = f"{Pinterv}({','.join(t)})"
                QOpList[intervset_str] = {"type": "none", "param": {"interv": intervset, "var": t}}
            return

        amat_t, names_t = get_induced_pag(amat, t, all_names)
        amat_c, names_c = get_induced_pag(amat, c, all_names)
        buckets_t = get_bucket_list(amat_t, names_t)


        for b_t in buckets_t:
            if all(b in t_minus_c for b in b_t):


                pcb = get_pc_component_a(amat, amat_t, b_t, all_names)
                poss_de_b = get_poss_descendants(amat_t, b_t, names_t)
                inter_b = [v for v in pcb if v in poss_de_b]

                if all(v in b_t for v in inter_b):
                    if verbose:
                        print(f"Cond. in line 6 is satisfied for bucket {{{','.join(b_t)}}}")

                    t_minus_b = [v for v in t if v not in b_t]
                    intervset = [v for v in vnames if v not in t_minus_b]
                    intervset_str = "obs"
                    Pinterv = "P"
                    if len(intervset) > 0:
                        intervset_str = ",".join(intervset)
                        Pinterv = f"P_{{{intervset_str}}}"

                    if verbose:
                        print(f"Q[T\\B] = {Pinterv}")

                    v_minus_t = [v for v in vnames if v not in t]
                    P_v_minus_t = "P"
                    if len(v_minus_t) > 0:
                        P_v_minus_t = f"P_{{{','.join(v_minus_t)}}}"

                    if verbose:
                        print(f"Computing Q[T\\B]=Q[{','.join(t_minus_b)}]={Pinterv} "
                              f"from Q=Q[T]=Q[{','.join(t)}]={P_v_minus_t} via Prop. 6")


                    t_minus_poss_de_b = [v for v in t if v not in poss_de_b]
                    QOpList[intervset_str] = {
                        "type": "prop6",
                        "param": {
                            "interv": v_minus_t,
                            "num.var": t,
                            "den.var": b_t,
                            "den.cond": t_minus_poss_de_b
                        }
                    }

                    Qtminusb_str = (f"\\frac{{{P_v_minus_t}({','.join(t)})}}"
                                   f"{{{P_v_minus_t}({','.join(b_t)} | {','.join(t_minus_poss_de_b)})}}")
                    QExprList[intervset_str] = Qtminusb_str

                    identify(c, t_minus_b)
                    return


        for b_t in buckets_t:
            if all(b in c for b in b_t):


                region_bt = get_region(amat, amat_c, b_t, names_c)
                c_minus_region = [v for v in c if v not in region_bt]

                if len(c_minus_region) > 0:
                    if verbose:
                        print(f"Cond. in line 9 is satisfied for bucket {{{','.join(b_t)}}}")

                    region_c_minus_rb = get_region(amat, amat_c, c_minus_region, names_c)
                    region_inter = [v for v in region_bt if v in region_c_minus_rb]


                    if set(region_bt) == set(c) or set(region_c_minus_rb) == set(c):

                        continue

                    if verbose:
                        print(f"Computing Q[C]=Q[{','.join(c)}]={Pinterv} via Prop. 7")
                        print(f"R_b: {','.join(region_bt)}")
                        print(f"R_cminusrb: {','.join(region_c_minus_rb)}")
                        print(f"R_inter: {','.join(region_inter)}")

                    identify(region_bt, t)
                    identify(region_c_minus_rb, t)
                    if len(region_inter) > 0:
                        identify(region_inter, t)

                    rb_interv = [v for v in vnames if v not in region_bt]
                    rcmb_interv = [v for v in vnames if v not in region_c_minus_rb]
                    rinter_interv = [v for v in vnames if v not in region_inter]


                    QOpList[intervset_str] = {
                        "type": "prop7",
                        "param": {
                            "num.prod1": rb_interv,
                            "num.prod2": rcmb_interv,
                            "den": rinter_interv
                        }
                    }

                    QRb_str = "P"
                    if len(rb_interv) > 0:
                        QRb_str = f"P_{{{','.join(rb_interv)}}}"

                    Qcminusrb_str = "P"
                    if len(rcmb_interv) > 0:
                        Qcminusrb_str = f"P_{{{','.join(rcmb_interv)}}}"

                    Qinter_str = "P"
                    if len(rinter_interv) > 0:
                        Qinter_str = f"P_{{{','.join(rinter_interv)}}}"

                    Qc_str = f"\\frac{{{QRb_str} . {Qcminusrb_str}}}{{{Qinter_str}}}"
                    QExprList[intervset_str] = Qc_str

                    return

        raise ValueError(f"Q[{','.join(c)}] is not identifiable from Q[{','.join(t)}]")


    v = all_names
    v_minus_x = [name for name in v if name not in x]
    amat_v_minus_x, names_v_minus_x = get_induced_pag(amat, v_minus_x, all_names)

    d = get_poss_ancestors(amat_v_minus_x, y, names_v_minus_x)
    d_minus_y = [di for di in d if di not in y]


    intervset_str = "obs"
    Pinterv = "P"
    if len(x) > 0:
        intervset_str = ",".join(x)
        Pinterv = f"P_{{{intervset_str}}}"
    query = f"{Pinterv}({','.join(y)})"

    try:
        identify(d, v)
        identified = True
    except ValueError as err:
        print(f"FAIL: {err}")
        return IDPResult(False, query)

    qd_intervset = [v_i for v_i in v if v_i not in d]
    qd_intervset_str = "obs"
    if len(qd_intervset) > 0:
        qd_intervset_str = ",".join(qd_intervset)

    if len(d_minus_y) > 0:
        sumset_exp = f"\\sum_{{{','.join(d_minus_y)}}}"
        QExprList[query] = f"{sumset_exp}{QExprList[qd_intervset_str]}"
        QOpList[query] = {"type": "sumset", "param": {"sumset": d_minus_y, "interv": qd_intervset}}
    else:
        QExprList[query] = QExprList[qd_intervset_str]
        if qd_intervset_str in QExprList:
            del QExprList[qd_intervset_str]
        QOpList[query] = QOpList[qd_intervset_str]
        if qd_intervset_str in QOpList:
            del QOpList[qd_intervset_str]

    return IDPResult(True, query, QOpList, QExprList)
