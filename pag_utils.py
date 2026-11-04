import numpy as np
from typing import List, Set, Optional, Tuple, Dict, Any
from collections import deque


def get_induced_pag(amat: np.ndarray, cnames: List[str],
                    all_names: List[str]) -> Tuple[np.ndarray, List[str]]:

    indices = [all_names.index(name) for name in cnames]
    ind_amat = amat[np.ix_(indices, indices)].copy()
    return ind_amat, cnames


def get_poss_ancestors(amat: np.ndarray, ynames: List[str],
                       all_names: List[str]) -> List[str]:

    n = len(all_names)
    yids = [all_names.index(name) for name in ynames]

    ancestors = set()
    for yid in yids:

        visited = set()
        queue = deque([yid])
        visited.add(yid)

        while queue:
            node = queue.popleft()
            ancestors.add(node)


            for i in range(n):
                if i not in visited:


                    if amat[node, i] != 0 and amat[i, node] != 0:

                        if amat[node, i] == 2 or amat[node, i] == 1:
                            visited.add(i)
                            queue.append(i)

    return [all_names[i] for i in ancestors]


def get_poss_descendants(amat: np.ndarray, ynames: List[str],
                         all_names: List[str]) -> List[str]:

    n = len(all_names)
    yids = [all_names.index(name) for name in ynames]

    descendants = set()
    for yid in yids:

        visited = set()
        queue = deque([yid])
        visited.add(yid)

        while queue:
            node = queue.popleft()
            descendants.add(node)


            for i in range(n):
                if i not in visited:


                    if amat[node, i] != 0 and amat[i, node] != 0:
                        if amat[i, node] == 2 or amat[i, node] == 1:
                            visited.add(i)
                            queue.append(i)

    return [all_names[i] for i in descendants]


def get_cc_nodes(amat: np.ndarray, nodes: List[str], excludenodes: List[str],
                 all_names: List[str]) -> List[str]:

    ccnodes = []
    for node in nodes:
        node_idx = all_names.index(node)
        for i, name in enumerate(all_names):
            if amat[i, node_idx] == 1 and amat[node_idx, i] == 1:
                if name not in excludenodes and name not in ccnodes:
                    ccnodes.append(name)
    return ccnodes


def visible_edge(amat: np.ndarray, a: int, b: int, all_names: List[str]) -> bool:

    n = len(all_names)


    if amat[b, a] != 2 or amat[a, b] != 3:
        return False


    for c in range(n):
        if c == a or c == b:
            continue

        if amat[c, b] != 0 or amat[b, c] != 0:
            continue


        if amat[a, c] == 2 and amat[c, a] == 3:
            return False


    return True


def visible_edge_by_names(amat: np.ndarray, v1name: str, v2name: str,
                          all_names: List[str]) -> bool:

    iv1 = all_names.index(v1name)
    iv2 = all_names.index(v2name)
    return visible_edge(amat, iv1, iv2, all_names)


def get_visible_nodes_from_x(amat: np.ndarray, xname: str,
                             all_names: List[str]) -> List[str]:

    ix = all_names.index(xname)
    vis_nodes = []


    for i, name in enumerate(all_names):
        if amat[i, ix] == 3:
            if amat[ix, i] == 2:
                if visible_edge(amat, ix, i, all_names):
                    vis_nodes.append(name)

    return vis_nodes


def get_inv_poss_parents_a(amat_v: np.ndarray, amat: np.ndarray,
                           node_a: str, all_names: List[str]) -> List[str]:

    inv_poss_par = []
    node_a_idx = all_names.index(node_a)


    for i, name in enumerate(all_names):
        if amat[node_a_idx, i] == 2 and amat[i, node_a_idx] == 1:
            inv_poss_par.append(name)


    for i, name in enumerate(all_names):
        if amat[node_a_idx, i] == 2 and amat[i, node_a_idx] == 3:
            if not visible_edge_by_names(amat_v, name, node_a, all_names):
                inv_poss_par.append(name)

    return inv_poss_par


def get_inv_poss_children_a(amat_v: np.ndarray, amat: np.ndarray,
                            node_a: str, all_names: List[str]) -> List[str]:

    inv_poss_child = []


    if node_a not in all_names:
        return inv_poss_child

    node_a_idx = all_names.index(node_a)
    n = min(amat.shape[0], len(all_names))


    for i in range(n):
        if i < len(all_names):
            name = all_names[i]
            if i < amat.shape[0] and node_a_idx < amat.shape[1]:
                if amat[i, node_a_idx] == 1 and amat[node_a_idx, i] == 2:
                    inv_poss_child.append(name)


    for i in range(n):
        if i < len(all_names):
            name = all_names[i]
            if i < amat.shape[0] and node_a_idx < amat.shape[1]:
                if amat[i, node_a_idx] == 3 and amat[node_a_idx, i] == 2:

                    if node_a in all_names and name in all_names:
                        if not visible_edge_by_names(amat_v, node_a, name, all_names):
                            inv_poss_child.append(name)

    return inv_poss_child


def get_pc_component_a(amat_v: np.ndarray, amat: np.ndarray,
                       nodes_a: List[str], all_names_v: List[str]) -> List[str]:


    n_induced = amat.shape[0]


    pcc_nodes_a = []

    for node_a in nodes_a:
        if node_a not in all_names_v:
            continue

        node_a_idx_v = all_names_v.index(node_a)


        inv_poss_ch = []


        for i, name in enumerate(all_names_v):
            if i >= amat_v.shape[0]:
                continue
            if node_a_idx_v >= amat_v.shape[0]:
                continue


            if amat_v[i, node_a_idx_v] == 1 and amat_v[node_a_idx_v, i] == 2:
                inv_poss_ch.append(name)

            elif amat_v[i, node_a_idx_v] == 3 and amat_v[node_a_idx_v, i] == 2:
                if not visible_edge(amat_v, node_a_idx_v, i, all_names_v):
                    inv_poss_ch.append(name)

        new_nodes = [node_a] + inv_poss_ch
        pcc_a = list(new_nodes)
        hh_nodes = []

        while len(new_nodes) > 0:
            for node in new_nodes:
                if node not in all_names_v:
                    continue
                node_idx = all_names_v.index(node)
                if node_idx >= amat_v.shape[0]:
                    continue


                for i, name in enumerate(all_names_v):
                    if i >= amat_v.shape[0]:
                        continue
                    if amat_v[i, node_idx] == 2 and amat_v[node_idx, i] == 2:
                        if name not in pcc_a:
                            hh_nodes.append(name)

            new_nodes = list(set(hh_nodes) - set(pcc_a))
            pcc_a.extend(new_nodes)
            hh_nodes = []


        poss_par = []
        for pcc_a_node in pcc_a:
            if pcc_a_node not in all_names_v:
                continue
            pcc_node_idx = all_names_v.index(pcc_a_node)
            if pcc_node_idx >= amat_v.shape[0]:
                continue


            for i, name in enumerate(all_names_v):
                if i >= amat_v.shape[0]:
                    continue

                if amat_v[pcc_node_idx, i] == 2 and amat_v[i, pcc_node_idx] == 1:
                    if name not in poss_par:
                        poss_par.append(name)

                elif amat_v[pcc_node_idx, i] == 2 and amat_v[i, pcc_node_idx] == 3:
                    if not visible_edge(amat_v, i, pcc_node_idx, all_names_v):
                        if name not in poss_par:
                            poss_par.append(name)


        cc_nodes = []
        for i, name in enumerate(all_names_v):
            if i >= amat_v.shape[0]:
                continue
            if amat_v[i, node_a_idx_v] == 1 and amat_v[node_a_idx_v, i] == 1:
                cc_nodes.append(name)

        pcc_a.extend([n for n in cc_nodes + poss_par if n not in pcc_a])
        pcc_nodes_a.extend(pcc_a)

    return list(set(pcc_nodes_a))


def get_bucket(amat: np.ndarray, node: str, all_names: List[str]) -> List[str]:

    cur_nodes = [node]
    bucket = list(cur_nodes)
    exclude_nodes = []

    while True:
        cc_nodes = get_cc_nodes(amat, cur_nodes, exclude_nodes, all_names)
        if len(cc_nodes) == 0:
            break
        exclude_nodes.extend(bucket)
        bucket.extend(cc_nodes)
        cur_nodes = cc_nodes

    return bucket


def get_bucket_list(amat: np.ndarray, all_names: List[str]) -> List[List[str]]:

    buckets = []
    remaining = list(all_names)

    while len(remaining) > 0:
        bucket = get_bucket(amat, remaining[0], all_names)
        buckets.append(bucket)
        remaining = [n for n in remaining if n not in bucket]

    return buckets


def get_region(amat_v: np.ndarray, amat: np.ndarray,
               nodes_a: List[str], all_names: List[str]) -> List[str]:

    region_a = []
    v_pcc_as = get_pc_component_a(amat_v, amat, nodes_a, all_names)

    for v_pcc_a in v_pcc_as:
        bucket = get_bucket(amat, v_pcc_a, all_names)
        region_a.extend([n for n in bucket if n not in region_a])

    return region_a


def get_adj_nodes(amat: np.ndarray, x: str, all_names: List[str]) -> List[str]:

    x_idx = all_names.index(x)
    adj_nodes = []
    for i, name in enumerate(all_names):
        if amat[i, x_idx] != 0:
            adj_nodes.append(name)
    return adj_nodes


def is_collider(amat: np.ndarray, triplet: List[str], all_names: List[str]) -> bool:

    if len(triplet) != 3:
        return False
    vi = all_names.index(triplet[0])
    vm = all_names.index(triplet[1])
    vj = all_names.index(triplet[2])
    return amat[vm, vi] == 2 and amat[vm, vj] == 2


def is_definite_non_collider(amat: np.ndarray, triplet: List[str],
                              all_names: List[str]) -> bool:

    if len(triplet) != 3:
        return False
    vi = all_names.index(triplet[0])
    vm = all_names.index(triplet[1])
    vj = all_names.index(triplet[2])


    if amat[vm, vi] == 3 or amat[vm, vj] == 3:
        return True

    if amat[vm, vi] == 1 and amat[vm, vj] == 1 and amat[vi, vj] == 0:
        return True
    return False


def search_am_descendants(amat: np.ndarray, start: int) -> List[int]:

    n = amat.shape[0]
    descendants = []
    visited = set()
    queue = deque([start])
    visited.add(start)

    while queue:
        node = queue.popleft()
        descendants.append(node)

        for i in range(n):
            if i not in visited:

                if amat[i, node] == 2 and amat[node, i] == 3:
                    visited.add(i)
                    queue.append(i)

    return descendants


def is_def_m_con_triplet(amat: np.ndarray, vi_name: str, vm_name: str,
                          vj_name: str, z: List[str], all_names: List[str]) -> bool:

    triplet = [vi_name, vm_name, vj_name]

    if is_collider(amat, triplet, all_names):
        vm_id = all_names.index(vm_name)
        de_vm = search_am_descendants(amat, vm_id)
        de_vm_names = [all_names[i] for i in de_vm]

        if len(set(de_vm_names) & set(z)) == 0:
            return False
    elif is_definite_non_collider(amat, triplet, all_names):
        if vm_name in z:
            return False
    else:
        return False

    return True


def get_def_con_path(amat: np.ndarray, xnames: List[str], ynames: List[str],
                     snames: List[str], all_names: List[str],
                     verbose: bool = False) -> Optional[List[str]]:

    for x in xnames:
        for y in ynames:
            path_list = [[x]]

            while len(path_list) > 0:
                cur_path = path_list.pop(0)
                len_cur_path = len(cur_path)
                last_node = cur_path[-1]

                if last_node == y and len_cur_path == 2:
                    return cur_path

                if len_cur_path > 2:
                    vi_name = cur_path[-3]
                    vm_name = cur_path[-2]
                    vj_name = last_node

                    if not is_def_m_con_triplet(amat, vi_name, vm_name, vj_name,
                                                 snames, all_names):
                        continue
                    else:
                        if last_node == y:
                            if verbose:
                                print(f"connecting path: {cur_path}")
                            return cur_path


                adj_nodes = get_adj_nodes(amat, last_node, all_names)
                adj_nodes = [n for n in adj_nodes if n not in cur_path]

                if y in adj_nodes:
                    path_list.insert(0, cur_path + [y])
                    adj_nodes = [n for n in adj_nodes if n != y]

                for adj in adj_nodes:
                    path_list.append(cur_path + [adj])

    return None


def is_m_separated(amat: np.ndarray, xnames: List[str], ynames: List[str],
                   snames: List[str], all_names: List[str],
                   verbose: bool = False) -> bool:

    conn_path = get_def_con_path(amat, xnames, ynames, snames, all_names, verbose)
    return conn_path is None
