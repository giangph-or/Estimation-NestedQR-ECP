import heapq
import os
import sys
import time
import argparse
import itertools
import numpy as np
from mosek.fusion import *
from scipy.optimize import minimize, SR1
from scipy.special import logsumexp

sys.setrecursionlimit(100000)

global lambda_upper_bound; lambda_upper_bound = 1.0
global lambda_lower_bound; lambda_lower_bound = 1e-3


class Data:
    def __init__(self):
        self.nIndividuals = 0
        self.nAlternatives = 0
        self.nAttributes = 0
        self.nNests = 0
        self.attributes = []
        self.choice_sets = []
        self.choice_alternatives = []
        self.nests = []
        self.ub_lambdas = []
        self.lb_lambdas = []
        self.in_nest = []
        self.join_nest_choice_set = []
        self.weights = None

    def read_data(self, path):
        with open(path, 'r') as f:
            file = f.readlines()

        self.nIndividuals = int(file[0])
        self.nAlternatives = int(file[1])
        self.nAttributes = int(file[2])
        self.nNests = int(file[3])
        line = 4

        self.attributes = [[] for _ in range(self.nIndividuals)]

        for i in range(self.nIndividuals):
            for _ in range(self.nAlternatives):
                self.attributes[i].append(list(map(float, file[line].split())))
                line += 1
            line += 1

        for _ in range(self.nIndividuals):
            self.choice_sets.append(list(map(int, file[line].split())))
            line += 1
            self.choice_alternatives.append(int(file[line]))
            line += 1
        line += 1

        for _ in range(self.nNests):
            self.nests.append(list(map(int, file[line].split())))
            line += 1

        for j in range(self.nAlternatives):
            for n in range(self.nNests):
                if j in self.nests[n]:
                    self.in_nest.append(n)
                    break

        for n in range(self.nNests):
            self.join_nest_choice_set.append([])
            for c in range(self.nIndividuals):
                choice_set = set(self.choice_sets[c])
                join = [item for item in self.nests[n] if item in choice_set]
                self.join_nest_choice_set[n].append(join)

def aggressive_fbbt(lam_lb, lam_ub, b_lb, b_ub, gamma_lb, gamma_ub, tol=1e-4, max_iter=5):
    lam_lb   = np.array(lam_lb,   dtype=float)
    lam_ub   = np.array(lam_ub,   dtype=float)
    beta_lb  = np.array(b_lb,     dtype=float)[None, :]
    beta_ub  = np.array(b_ub,     dtype=float)[None, :]
    gamma_lb = np.array(gamma_lb, dtype=float)
    gamma_ub = np.array(gamma_ub, dtype=float)
 
    for _ in range(max_iter):
        old_l_lb, old_l_ub = lam_lb.copy(), lam_ub.copy()
        old_b_lb, old_b_ub = beta_lb.copy(), beta_ub.copy()
 
        # Tighten beta from lambda * gamma
        lam_choices   = np.array([lam_lb[:, None], lam_ub[:, None]])
        gamma_choices = np.array([gamma_lb, gamma_ub])
        products = lam_choices[:, None, :, :] * gamma_choices[None, :, :, :]
        beta_lb = np.maximum(beta_lb, np.max(np.min(products, axis=(0, 1)), axis=0, keepdims=True))
        beta_ub = np.minimum(beta_ub, np.min(np.max(products, axis=(0, 1)), axis=0, keepdims=True))
 
        # Tighten gamma from beta / lambda
        safe_l_lb = np.maximum(np.abs(lam_lb), 1e-12)
        safe_l_ub = np.maximum(np.abs(lam_ub), 1e-12)
        c1 = beta_lb / safe_l_lb[:, None];  c2 = beta_lb / safe_l_ub[:, None]
        c3 = beta_ub / safe_l_lb[:, None];  c4 = beta_ub / safe_l_ub[:, None]
        gamma_lb = np.maximum(gamma_lb, np.minimum.reduce([c1, c2, c3, c4]))
        gamma_ub = np.minimum(gamma_ub, np.maximum.reduce([c1, c2, c3, c4]))
 
        # Tighten lambda from beta / gamma
        safe_g_lb = np.where(np.abs(gamma_lb) < 1e-12, 1e-12, gamma_lb)
        safe_g_ub = np.where(np.abs(gamma_ub) < 1e-12, 1e-12, gamma_ub)
        corners = np.stack([beta_lb / safe_g_lb, beta_lb / safe_g_ub, beta_ub / safe_g_lb, beta_ub / safe_g_ub])
        per_attr_lam_lb = np.min(corners, axis=0)
        per_attr_lam_ub = np.max(corners, axis=0)
        gamma_straddles = (gamma_lb <= 1e-9) & (gamma_ub >= -1e-9)
        per_attr_lam_lb = np.where(gamma_straddles, lam_lb[:, None], per_attr_lam_lb)
        per_attr_lam_ub = np.where(gamma_straddles, lam_ub[:, None], per_attr_lam_ub)
        lam_lb = np.maximum(lam_lb, np.max(per_attr_lam_lb, axis=1))
        lam_ub = np.minimum(lam_ub, np.min(per_attr_lam_ub, axis=1))
 
        if (np.any(beta_lb > beta_ub + tol) or np.any(gamma_lb > gamma_ub + tol) or np.any(lam_lb > lam_ub + tol)):
            return None
 
        max_change = max(np.max(np.abs(lam_lb - old_l_lb)), np.max(np.abs(lam_ub - old_l_ub)), np.max(np.abs(beta_lb - old_b_lb)), np.max(np.abs(beta_ub - old_b_ub)))
        if max_change < tol:
            break

    return lam_lb.tolist(), lam_ub.tolist(), beta_lb.flatten().tolist(), beta_ub.flatten().tolist(), gamma_lb, gamma_ub

class LowerBoundSolver:
    def __init__(self, data, gap):
        self.data = data
        self.gap = gap
        self.M = Model('nl_lb')

        self.z = self.M.variable('z', [data.nIndividuals, data.nNests], Domain.unbounded())
        self.h = self.M.variable('h', [data.nIndividuals, data.nNests], Domain.greaterThan(0.0))
        self.k = self.M.variable('k', [data.nIndividuals, data.nAlternatives, data.nNests], Domain.greaterThan(0.0))
        self.y = self.M.variable('y', data.nIndividuals, Domain.unbounded())
        self.beta = self.M.variable('beta', data.nAttributes, Domain.inRange(beta_lower_bound, beta_upper_bound))
        self.lambdas = self.M.parameter(data.nNests)
        self.inv_lambdas = self.M.parameter(data.nNests)

        self.M.constraint("sum_h_c", Expr.sum(self.h, 1), Domain.lessThan(1.0))

        k_sums = [
            Expr.sum(Expr.vstack([self.k.index([n, j, l]) for j in data.join_nest_choice_set[l][n]]))
            for n in range(data.nIndividuals)
                for l in range(data.nNests)
                    if data.join_nest_choice_set[l][n]
        ]
        if k_sums:
            self.M.constraint("k_sum_bounds", Expr.vstack(k_sums), Domain.lessThan(1.0))

        for l in range(data.nNests):
            h_list, z_list, y_list = [], [], []
            for n in range(data.nIndividuals):
                if data.join_nest_choice_set[l][n]:
                    h_list.append(self.h.index([n, l]))
                    z_list.append(self.z.index([n, l]))
                    y_list.append(self.y.index(n))
                else:
                    self.M.constraint(f"h_zero_{n}_{l}", self.h.index([n, l]), Domain.equalsTo(0.0))

            if h_list:
                size = len(h_list)
                lam_l = self.lambdas.index(l)
                lam_z_list = [Expr.mul(z_item, lam_l) for z_item in z_list]
                
                cone_expr = Expr.hstack(Expr.reshape(Expr.vstack(h_list), [size, 1]), 
                                        Expr.constTerm([size, 1], 1.0), 
                                        Expr.sub(Expr.reshape(Expr.vstack(lam_z_list), [size, 1]), Expr.reshape(Expr.vstack(y_list), [size, 1])))
                self.M.constraint(f"exp_cone_h_nest_{l}", cone_expr, Domain.inPExpCone())

        for l in range(data.nNests):
            k_list, zbeta_list = [], []
            for n in range(data.nIndividuals):
                choices = data.join_nest_choice_set[l][n]
                if choices:
                    z_nl = self.z.index([n, l])
                    for j in choices:
                        k_list.append(self.k.index([n, j, l]))
                        util = Expr.add([
                            Expr.mul(data.attributes[n][j][b], self.beta.index(b))
                            for b in range(data.nAttributes)
                        ])
                        zbeta_list.append(Expr.sub(
                            Expr.mul(self.inv_lambdas.index(l), util),
                            z_nl,
                        ))

            if k_list:
                size = len(k_list)
                cone_expr = Expr.hstack(
                    Expr.reshape(Expr.vstack(k_list), [size, 1]),
                    Expr.constTerm([size, 1], 1.0),
                    Expr.reshape(Expr.vstack(zbeta_list), [size, 1]),
                )
                self.M.constraint(f"k_exp_cone_nest_{l}", cone_expr, Domain.inPExpCone())

        obj_terms = []
        self.obj_lambda_minus_1 = self.M.parameter(data.nNests)
        self.obj_inv_lambda = self.M.parameter(data.nNests)

        w = data.weights if getattr(data, 'weights', None) is not None else np.ones(data.nIndividuals)
        for n in range(data.nIndividuals):
            nest = data.in_nest[data.choice_alternatives[n]]
            z_term = Expr.mul(self.obj_lambda_minus_1.index(nest), self.z.index([n, nest]))
            utility_terms = [
                Expr.mul(data.attributes[n][data.choice_alternatives[n]][b],
                         Expr.mul(self.obj_inv_lambda.index(nest), self.beta.index(b)))
                for b in range(data.nAttributes)
            ]
            term = Expr.sub(Expr.add(z_term, Expr.add(utility_terms)), self.y.index(n))
            obj_terms.append(term if w[n] == 1.0 else Expr.mul(float(w[n]), term))

        self.M.objective(ObjectiveSense.Maximize, Expr.add(obj_terms))
        self.M.setSolverParam("intpntTolRelGap", min(gap, 1e-4))

    def solve_node(self, lambdas, remaining_time):
        self.lambdas.setValue(lambdas)
        inv_lambdas = [1.0 / x for x in lambdas]
        self.inv_lambdas.setValue(inv_lambdas)
        self.obj_lambda_minus_1.setValue([x - 1.0 for x in lambdas])
        self.obj_inv_lambda.setValue(inv_lambdas)

        self.M.setSolverParam("optimizerMaxTime", max(0.0, remaining_time))
        try:
            self.M.solve()
            status = self.M.getProblemStatus()
            if status in [ProblemStatus.PrimalAndDualFeasible, ProblemStatus.PrimalFeasible]:
                return True
            elif status == ProblemStatus.Unknown:
                try:
                    _ = self.M.primalObjValue()
                    return True
                except Exception:
                    return False
            return False
        except Exception:
            return False

    def get_results(self):
        return self.beta.level()

    def dispose(self):
        self.M.dispose()

class UpperBoundSolver:
    def __init__(self, data, gap):
        self.data = data
        self.gap = gap
        self.M = Model('nl_ub')
        self._beta_obbt_cursor = 0
        self.attr_arr = np.array(data.attributes)

        _N, _J, _L = data.nIndividuals, data.nAlternatives, data.nNests
        self._nest_mask = np.zeros((_L, _N, _J), dtype=bool)
        for _l in range(_L):
            for _n in range(_N):
                for _j in data.join_nest_choice_set[_l][_n]:
                    self._nest_mask[_l, _n, _j] = True
        self._nest_size = self._nest_mask.sum(axis=2)
        self._active_nl = self._nest_size > 0
        self._log_size = np.log(np.maximum(self._nest_size, 1))
        self._arangeN = np.arange(_N)
        self._chosen_arr = np.asarray(data.choice_alternatives, dtype=int)
        self._chosen_nest_arr = np.asarray([data.in_nest[j] for j in data.choice_alternatives], dtype=int)

        lambdas_lb = [lambda_lower_bound] * data.nNests
        lambdas_ub = [lambda_upper_bound] * data.nNests
        beta_lb = [beta_lower_bound] * data.nAttributes
        beta_ub = [beta_upper_bound] * data.nAttributes

        self.z = self.M.variable('z', [data.nIndividuals, data.nNests], Domain.unbounded())
        self.h = self.M.variable('h', [data.nIndividuals, data.nNests], Domain.greaterThan(0.0))
        self.k = self.M.variable('k', [data.nIndividuals, data.nAlternatives, data.nNests], Domain.greaterThan(0.0))
        self.y = self.M.variable('y', data.nIndividuals, Domain.unbounded())
        self.beta = self.M.variable('beta', data.nAttributes, Domain.unbounded())
        self.lambdas = self.M.variable('lambdas', data.nNests, Domain.unbounded())
        self.q = self.M.variable('q', [data.nIndividuals, data.nNests], Domain.unbounded())
        self.gamma = self.M.variable('gamma', [data.nNests, data.nAttributes], Domain.unbounded())

        self.p_lambdas_lb = self.M.parameter(data.nNests); self.p_lambdas_lb.setValue(lambdas_lb)
        self.p_lambdas_ub = self.M.parameter(data.nNests); self.p_lambdas_ub.setValue(lambdas_ub)
        self.p_z_lb = self.M.parameter([data.nIndividuals, data.nNests])
        self.p_z_ub = self.M.parameter([data.nIndividuals, data.nNests])
        self.p_beta_lb = self.M.parameter(data.nAttributes); self.p_beta_lb.setValue(beta_lb)
        self.p_beta_ub = self.M.parameter(data.nAttributes); self.p_beta_ub.setValue(beta_ub)
        self.p_q_lb = self.M.parameter([data.nIndividuals, data.nNests])
        self.p_q_ub = self.M.parameter([data.nIndividuals, data.nNests])
        self.p_gamma_lb = self.M.parameter([data.nNests, data.nAttributes])
        self.p_gamma_ub = self.M.parameter([data.nNests, data.nAttributes])

        self.p_rhs_mc1_q = self.M.parameter([data.nIndividuals, data.nNests])
        self.p_rhs_mc2_q = self.M.parameter([data.nIndividuals, data.nNests])
        self.p_rhs_mc3_q = self.M.parameter([data.nIndividuals, data.nNests])
        self.p_rhs_mc4_q = self.M.parameter([data.nIndividuals, data.nNests])

        self.p_lambdas_lb_mat = self.M.parameter([data.nNests, data.nAttributes])
        self.p_lambdas_ub_mat = self.M.parameter([data.nNests, data.nAttributes])

        self.p_rhs_mc1_beta = self.M.parameter([data.nNests, data.nAttributes])
        self.p_rhs_mc2_beta = self.M.parameter([data.nNests, data.nAttributes])
        self.p_rhs_mc3_beta = self.M.parameter([data.nNests, data.nAttributes])
        self.p_rhs_mc4_beta = self.M.parameter([data.nNests, data.nAttributes])

        # Bound constraints
        self.lambdas_lb_c = self.M.constraint("lambdas_lb_c", Expr.sub(self.lambdas, self.p_lambdas_lb), Domain.greaterThan(0))
        self.lambdas_ub_c = self.M.constraint("lambdas_ub_c", Expr.sub(self.p_lambdas_ub, self.lambdas), Domain.greaterThan(0))
        self.M.constraint("z_lb_c", Expr.sub(self.z, self.p_z_lb), Domain.greaterThan(0))
        self.M.constraint("z_ub_c", Expr.sub(self.p_z_ub, self.z), Domain.greaterThan(0))
        self.beta_lb_c = self.M.constraint("beta_lb_c", Expr.sub(self.beta, self.p_beta_lb), Domain.greaterThan(0))
        self.beta_ub_c = self.M.constraint("beta_ub_c", Expr.sub(self.p_beta_ub, self.beta), Domain.greaterThan(0))
        self.M.constraint("q_lb_c", Expr.sub(self.q, self.p_q_lb), Domain.greaterThan(0))
        self.M.constraint("q_ub_c", Expr.sub(self.p_q_ub, self.q), Domain.greaterThan(0))
        self.gamma_lb_c = self.M.constraint("gamma_lb_c", Expr.sub(self.gamma, self.p_gamma_lb), Domain.greaterThan(0))
        self.gamma_ub_c = self.M.constraint("gamma_ub_c", Expr.sub(self.p_gamma_ub, self.gamma), Domain.greaterThan(0))

        # McCormick constraints for q = lambda * z
        ones_N = Matrix.dense(data.nIndividuals, 1, 1.0)
        lambdas_mat = Expr.mul(ones_N, Expr.reshape(self.lambdas, [1, data.nNests]))
        z_lb_cols = [Expr.mul(self.z.slice([0, l], [data.nIndividuals, l + 1]), self.p_lambdas_lb.index(l)) for l in range(data.nNests)]
        z_ub_cols = [Expr.mul(self.z.slice([0, l], [data.nIndividuals, l + 1]), self.p_lambdas_ub.index(l)) for l in range(data.nNests)]
        z_times_lambdas_lb = Expr.hstack(z_lb_cols)
        z_times_lambdas_ub = Expr.hstack(z_ub_cols)
        self.M.constraint("mc1_q_c", Expr.add(Expr.sub(self.q, Expr.add(z_times_lambdas_lb, Expr.mulElm(self.p_z_lb, lambdas_mat))), self.p_rhs_mc1_q), Domain.greaterThan(0.0))
        self.M.constraint("mc2_q_c", Expr.add(Expr.sub(self.q, Expr.add(z_times_lambdas_ub, Expr.mulElm(self.p_z_ub, lambdas_mat))), self.p_rhs_mc2_q), Domain.greaterThan(0.0))
        self.M.constraint("mc3_q_c", Expr.add(Expr.sub(self.q, Expr.add(z_times_lambdas_lb, Expr.mulElm(self.p_z_ub, lambdas_mat))), self.p_rhs_mc3_q), Domain.lessThan(0.0))
        self.M.constraint("mc4_q_c", Expr.add(Expr.sub(self.q, Expr.add(z_times_lambdas_ub, Expr.mulElm(self.p_z_lb, lambdas_mat))), self.p_rhs_mc4_q), Domain.lessThan(0.0))

        # Perspective cuts
        self.p_qc_ub_a = self.M.parameter([data.nIndividuals, data.nNests])
        self.p_qc_ub_b = self.M.parameter([data.nIndividuals, data.nNests])
        self.p_qc_lb_a = [self.M.parameter([data.nIndividuals, data.nNests]) for _ in range(3)]
        self.p_qc_lb_b = [self.M.parameter([data.nIndividuals, data.nNests]) for _ in range(3)]
        self.M.constraint("q_persp_ub", Expr.sub(self.q, Expr.add(Expr.mulElm(self.p_qc_ub_a, lambdas_mat), self.p_qc_ub_b)), Domain.lessThan(0.0))
        for t in range(3):
            self.M.constraint(f"q_persp_lb_{t}", Expr.sub(self.q, Expr.add(Expr.mulElm(self.p_qc_lb_a[t], lambdas_mat), self.p_qc_lb_b[t])), Domain.greaterThan(0.0))

        for l in range(data.nNests):
            lam_l = self.lambdas.index(l)
            beta_row = self.beta
            l_lb = self.p_lambdas_lb.index(l)
            l_ub = self.p_lambdas_ub.index(l)
            g_lb_slice = self.p_gamma_lb.slice([l, 0], [l + 1, data.nAttributes])
            g_ub_slice = self.p_gamma_ub.slice([l, 0], [l + 1, data.nAttributes])
            gamma_l = Expr.flatten(self.gamma.slice([l, 0], [l + 1, data.nAttributes]))
            rhs_mc1 = Expr.flatten(self.p_rhs_mc1_beta.slice([l, 0], [l + 1, data.nAttributes]))
            rhs_mc2 = Expr.flatten(self.p_rhs_mc2_beta.slice([l, 0], [l + 1, data.nAttributes]))
            rhs_mc3 = Expr.flatten(self.p_rhs_mc3_beta.slice([l, 0], [l + 1, data.nAttributes]))
            rhs_mc4 = Expr.flatten(self.p_rhs_mc4_beta.slice([l, 0], [l + 1, data.nAttributes]))
            self.M.constraint(f"mc1_b_{l}", Expr.add(Expr.sub(beta_row, Expr.add(Expr.mul(l_lb, gamma_l), Expr.flatten(Expr.mul(lam_l, g_lb_slice)))), rhs_mc1), Domain.greaterThan(0.0))
            self.M.constraint(f"mc2_b_{l}", Expr.add(Expr.sub(beta_row, Expr.add(Expr.mul(l_ub, gamma_l), Expr.flatten(Expr.mul(lam_l, g_ub_slice)))), rhs_mc2), Domain.greaterThan(0.0))
            self.M.constraint(f"mc3_b_{l}", Expr.add(Expr.sub(beta_row, Expr.add(Expr.mul(l_lb, gamma_l), Expr.flatten(Expr.mul(lam_l, g_ub_slice)))), rhs_mc3), Domain.lessThan(0.0))
            self.M.constraint(f"mc4_b_{l}", Expr.add(Expr.sub(beta_row, Expr.add(Expr.mul(l_ub, gamma_l), Expr.flatten(Expr.mul(lam_l, g_lb_slice)))), rhs_mc4), Domain.lessThan(0.0))

        self.M.constraint("sum_h_c", Expr.sum(self.h, 1), Domain.lessThan(1.0))

        k_sums = [
            Expr.sum(Expr.vstack([self.k.index([n, j, l]) for j in data.join_nest_choice_set[l][n]]))
            for n in range(data.nIndividuals) for l in range(data.nNests)
                if data.join_nest_choice_set[l][n]
        ]
        if k_sums:
            self.M.constraint("k_sum_bounds", Expr.vstack(k_sums), Domain.lessThan(1.0))

        for l in range(data.nNests):
            h_list, q_list, y_list = [], [], []
            for n in range(data.nIndividuals):
                if data.join_nest_choice_set[l][n]:
                    h_list.append(self.h.index([n, l]))
                    q_list.append(self.q.index([n, l]))
                    y_list.append(self.y.index(n))
                else:
                    self.M.constraint(f"h_zero_{n}_{l}", self.h.index([n, l]), Domain.equalsTo(0.0))

            if h_list:
                size = len(h_list)
                cone_expr = Expr.hstack(
                    Expr.reshape(Expr.vstack(h_list), [size, 1]),
                    Expr.constTerm([size, 1], 1.0),
                    Expr.sub(Expr.reshape(Expr.vstack(q_list), [size, 1]),
                             Expr.reshape(Expr.vstack(y_list), [size, 1])),
                )
                self.M.constraint(f"exp_cone_h_nest_{l}", cone_expr, Domain.inPExpCone())

        for l in range(data.nNests):
            k_list, zbeta_list = [], []
            for n in range(data.nIndividuals):
                choices = data.join_nest_choice_set[l][n]
                if choices:
                    z_nl = self.z.index([n, l])
                    for j in choices:
                        k_list.append(self.k.index([n, j, l]))
                        util = Expr.add([
                            Expr.mul(data.attributes[n][j][b], self.gamma.index([l, b]))
                            for b in range(data.nAttributes)
                        ])
                        zbeta_list.append(Expr.sub(util, z_nl))

            if k_list:
                size = len(k_list)
                cone_expr = Expr.hstack(
                    Expr.reshape(Expr.vstack(k_list), [size, 1]),
                    Expr.constTerm([size, 1], 1.0),
                    Expr.reshape(Expr.vstack(zbeta_list), [size, 1]),
                )
                self.M.constraint(f"k_exp_cone_nest_{l}", cone_expr, Domain.inPExpCone())

        # Utility upper-bound cuts (u[n,j,l] <= q_ub[n,l])
        self._util_cut_indices = []
        util_cut_exprs_lhs = []
        for l in range(data.nNests):
            for n in range(data.nIndividuals):
                for j in data.join_nest_choice_set[l][n]:
                    self._util_cut_indices.append((n, j, l))
                    lhs = Expr.add([
                        Expr.mul(data.attributes[n][j][b], self.gamma.index([l, b]))
                        for b in range(data.nAttributes)
                    ])
                    util_cut_exprs_lhs.append(lhs)

        n_cuts = len(self._util_cut_indices)
        self.p_util_ub = self.M.parameter(n_cuts)
        self.p_util_ub.setValue([1e8] * n_cuts)
        self._uc_n = np.array([n for (n, j, l) in self._util_cut_indices], dtype=int)
        self._uc_j = np.array([j for (n, j, l) in self._util_cut_indices], dtype=int)
        self._uc_l = np.array([l for (n, j, l) in self._util_cut_indices], dtype=int)

        if n_cuts > 0:
            self.M.constraint("util_ub_cuts", Expr.sub(Expr.vstack(util_cut_exprs_lhs), self.p_util_ub), Domain.lessThan(0.0))

        obj_terms = []
        w = data.weights if getattr(data, 'weights', None) is not None else np.ones(data.nIndividuals)
        for n in range(data.nIndividuals):
            nest = data.in_nest[data.choice_alternatives[n]]
            chosen_j = data.choice_alternatives[n]
            utility = Expr.add([
                Expr.mul(data.attributes[n][chosen_j][b], self.gamma.index([nest, b]))
                for b in range(data.nAttributes)
            ])
            term = Expr.sub(
                Expr.add(self.q.index([n, nest]), utility),
                Expr.add(self.z.index([n, nest]), self.y.index(n)),
            )
            obj_terms.append(term if w[n] == 1.0 else Expr.mul(float(w[n]), term))

        self.obj_expr = Expr.add(obj_terms)
        self.M.objective(ObjectiveSense.Maximize, self.obj_expr)
        self.M.setSolverParam("intpntTolRelGap", min(gap, 1e-4))

    def _util_bounds(self, beta_lb, beta_ub):
        prod_lb = self.attr_arr * np.asarray(beta_lb, dtype=float)
        prod_ub = self.attr_arr * np.asarray(beta_ub, dtype=float)
        util_lb_all = np.sum(np.minimum(prod_lb, prod_ub), axis=2)
        util_ub_all = np.sum(np.maximum(prod_lb, prod_ub), axis=2)
        return util_lb_all, util_ub_all

    @staticmethod
    def _masked_lse(vals):
        m = np.max(vals, axis=-1)
        safe_m = np.where(np.isfinite(m), m, 0.0)
        s = np.sum(np.exp(vals - safe_m[..., None]), axis=-1)
        lse = safe_m + np.log(np.maximum(s, 1e-300))
        return np.where(np.isfinite(m), lse, -np.inf), m

    def _persp_cut_coeffs(self, lambdas_lb, lambdas_ub, beta_lb, beta_ub):
        # q = lam*lse(u/lam) is the perspective of lse: convex in lam and pinned inside [max_j u_j, max_j u_j + lam*log K].
        N, L = self.data.nIndividuals, self.data.nNests
        util_lb_all, util_ub_all = self._util_bounds(beta_lb, beta_ub)
        self._last_util_bounds = (util_lb_all, util_ub_all)

        a_ub = np.zeros((N, L)); b_ub = np.full((N, L), 1e9)
        a_lb = np.zeros((3, N, L)); b_lb = np.full((3, N, L), -1e9)
        q_plb = np.full((N, L), -1e6); q_pub = np.full((N, L), 1e6)

        def psi_vec(u_masked, lam):
            # (N,) values of m + lam*log(sum exp((u-m)/lam)) over masked rows
            m = np.max(u_masked, axis=1)
            safe_m = np.where(np.isfinite(m), m, 0.0)
            se = np.sum(np.exp((u_masked - safe_m[:, None]) / lam), axis=1)
            return safe_m + lam * np.log(np.maximum(se, 1e-300))

        def tangent_vec(u_masked, lam_hat):
            m = np.max(u_masked, axis=1)
            safe_m = np.where(np.isfinite(m), m, 0.0)
            e = np.exp((u_masked - safe_m[:, None]) / lam_hat)
            se = np.maximum(np.sum(e, axis=1), 1e-300)
            s = e / se[:, None]
            val = safe_m + lam_hat * np.log(se)
            slope = -np.sum(s * np.log(np.maximum(s, 1e-300)), axis=1)
            return slope, val - slope * lam_hat

        for l in range(L):
            active = self._active_nl[l]
            if not np.any(active):
                continue
            lo = max(float(lambdas_lb[l]), 1e-9)
            hi = max(float(lambdas_ub[l]), lo)
            u_ub_m = np.where(self._nest_mask[l], util_ub_all, -np.inf)
            u_lb_m = np.where(self._nest_mask[l], util_lb_all, -np.inf)

            p_hi = psi_vec(u_ub_m, hi)
            if hi - lo > 1e-9:
                p_lo = psi_vec(u_ub_m, lo)
                a = (p_hi - p_lo) / (hi - lo)
            else:
                a, _ = tangent_vec(u_ub_m, hi)
            a_ub[:, l] = np.where(active, a, 0.0)
            b_ub[:, l] = np.where(active, p_hi - a * hi, 1e9)

            for t, lam_hat in enumerate((lo, 0.5 * (lo + hi), hi)):
                slope, icpt = tangent_vec(u_lb_m, lam_hat)
                a_lb[t, :, l] = np.where(active, slope, 0.0)
                b_lb[t, :, l] = np.where(active, icpt, -1e9)

            q_plb[:, l] = np.where(active, np.max(u_lb_m, axis=1), -1e6)
            q_pub[:, l] = np.where(active, np.max(u_ub_m, axis=1) + hi * self._log_size[l], 1e6)

        return a_ub, b_ub, a_lb, b_lb, q_plb, q_pub

    def compute_z_bounds_from_gamma(self, gamma_lb, gamma_ub):
        # z_nl = lse_j(x_nj' gamma_l): bounds straight from the gamma box, with no 1/lambda blow-up.
        N, L = self.data.nIndividuals, self.data.nNests
        gamma_lb = np.asarray(gamma_lb, dtype=float)
        gamma_ub = np.asarray(gamma_ub, dtype=float)
        z_lb = np.full((N, L), -1e6)
        z_ub = np.full((N, L), 1e6)
        for l in range(L):
            active = self._active_nl[l]
            if not np.any(active):
                continue
            p1 = self.attr_arr * gamma_lb[l]
            p2 = self.attr_arr * gamma_ub[l]
            xi_lb = np.where(self._nest_mask[l], np.sum(np.minimum(p1, p2), axis=2), -np.inf)
            xi_ub = np.where(self._nest_mask[l], np.sum(np.maximum(p1, p2), axis=2), -np.inf)
            zl, _ = self._masked_lse(xi_lb)
            zu, mu = self._masked_lse(xi_ub)
            zu = np.minimum(zu, np.where(np.isfinite(mu), mu, 0.0) + self._log_size[l])
            z_lb[:, l] = np.where(active, zl, -1e6)
            z_ub[:, l] = np.where(active, zu, 1e6)
        return z_lb, z_ub

    def compute_z_bounds(self, lambdas_lb, lambdas_ub, beta_lb, beta_ub):
        util_lb_all, util_ub_all = self._util_bounds(beta_lb, beta_ub)

        N = self.data.nIndividuals
        L = self.data.nNests
        z_lb = np.zeros((N, L))
        z_ub = np.zeros((N, L))

        for l in range(L):
            active = self._active_nl[l]
            if not np.any(active):
                continue
            lam_lb_l = max(float(lambdas_lb[l]), 1e-12)
            lam_ub_l = max(float(lambdas_ub[l]), 1e-12)

            # u/lam is linear in 1/lam, so per-component extremes sit at the lambda endpoints.
            scaled_lb = np.where(self._nest_mask[l],
                                 np.minimum(util_lb_all / lam_lb_l, util_lb_all / lam_ub_l), -np.inf)
            scaled_ub = np.where(self._nest_mask[l],
                                 np.maximum(util_ub_all / lam_lb_l, util_ub_all / lam_ub_l), -np.inf)

            zl, _ = self._masked_lse(scaled_lb)
            zu, mu = self._masked_lse(scaled_ub)
            zu = np.minimum(zu, np.where(np.isfinite(mu), mu, 0.0) + self._log_size[l])
            z_lb[:, l] = np.where(active, zl, 0.0)
            z_ub[:, l] = np.where(active, zu, 0.0)

        z_lb = np.nan_to_num(z_lb, nan=-1e6, neginf=-1e6, posinf=1e6)
        z_ub = np.nan_to_num(z_ub, nan=1e6, neginf=-1e6, posinf=1e6)
        return z_lb, z_ub

    def compute_gamma_bounds(self, lambdas_lb, lambdas_ub, beta_lb, beta_ub):
        lam_lb = np.asarray(lambdas_lb, dtype=float)[:, None]
        lam_ub = np.asarray(lambdas_ub, dtype=float)[:, None]
        beta_lb = np.asarray(beta_lb, dtype=float)[None, :]
        beta_ub = np.asarray(beta_ub, dtype=float)[None, :]

        c1 = beta_lb / lam_lb
        c2 = beta_lb / lam_ub
        c3 = beta_ub / lam_lb
        c4 = beta_ub / lam_ub

        gamma_lb = np.minimum.reduce([c1, c2, c3, c4])
        gamma_ub = np.maximum.reduce([c1, c2, c3, c4])
        return gamma_lb, gamma_ub

    def compute_zq_bounds(self, lambdas_lb, lambdas_ub, beta_lb, beta_ub, max_iter=3, tol=1e-5, q_floor=None, q_cap=None, z_floor=None, z_cap=None):
        lam_lb_arr = np.asarray(lambdas_lb, dtype=float)
        lam_ub_arr = np.asarray(lambdas_ub, dtype=float)
        safe_lb = np.maximum(lam_lb_arr, 1e-12)[None, :]
        safe_ub = np.maximum(lam_ub_arr, 1e-12)[None, :]
        lam_lb_row = lam_lb_arr[None, :]
        lam_ub_row = lam_ub_arr[None, :]

        z_lb_analytic, z_ub_analytic = self.compute_z_bounds(lambdas_lb, lambdas_ub, beta_lb, beta_ub)
        if z_floor is not None:
            z_lb_analytic = np.maximum(z_lb_analytic, z_floor)
        if z_cap is not None:
            z_ub_analytic = np.minimum(z_ub_analytic, z_cap)
        z_ub_analytic = np.maximum(z_ub_analytic, z_lb_analytic)
        z_lb = z_lb_analytic.copy()
        z_ub = z_ub_analytic.copy()

        def clamp_q(q_lb, q_ub):
            if q_floor is not None:
                q_lb = np.maximum(q_lb, q_floor)
            if q_cap is not None:
                q_ub = np.minimum(q_ub, q_cap)
            return q_lb, np.maximum(q_ub, q_lb)

        for _ in range(max_iter):
            z_lb_prev, z_ub_prev = z_lb.copy(), z_ub.copy()

            q_lb = np.minimum.reduce([lam_lb_row*z_lb, lam_lb_row*z_ub, lam_ub_row*z_lb, lam_ub_row*z_ub])
            q_ub = np.maximum.reduce([lam_lb_row*z_lb, lam_lb_row*z_ub, lam_ub_row*z_lb, lam_ub_row*z_ub])
            q_lb, q_ub = clamp_q(q_lb, q_ub)

            z_from_q_lb = np.minimum.reduce([q_lb/safe_lb, q_lb/safe_ub, q_ub/safe_lb, q_ub/safe_ub])
            z_from_q_ub = np.maximum.reduce([q_lb/safe_lb, q_lb/safe_ub, q_ub/safe_lb, q_ub/safe_ub])

            z_lb = np.maximum(z_lb_analytic, z_from_q_lb)
            z_ub = np.minimum(z_ub_analytic, z_from_q_ub)
            z_ub = np.maximum(z_ub, z_lb)

            if (np.max(np.abs(z_lb - z_lb_prev)) < tol and np.max(np.abs(z_ub - z_ub_prev)) < tol):
                break

        q_lb = np.minimum.reduce([lam_lb_row*z_lb, lam_lb_row*z_ub, lam_ub_row*z_lb, lam_ub_row*z_ub])
        q_ub = np.maximum.reduce([lam_lb_row*z_lb, lam_lb_row*z_ub, lam_ub_row*z_lb, lam_ub_row*z_ub])
        q_lb, q_ub = clamp_q(q_lb, q_ub)
 
        z_lb = np.nan_to_num(z_lb, nan=-1e6, neginf=-1e6, posinf=1e6)
        z_ub = np.nan_to_num(z_ub, nan= 1e6, neginf=-1e6, posinf=1e6)
        q_lb = np.nan_to_num(q_lb, nan=-1e6, neginf=-1e6, posinf=1e6)
        q_ub = np.nan_to_num(q_ub, nan= 1e6, neginf=-1e6, posinf=1e6)
        return z_lb, z_ub, q_lb, q_ub

    def solve_node(self, lambdas_lb, lambdas_ub, beta_lb, beta_ub, remaining_time, global_lb=None, gamma_box=None):
        # Returns 'ok' (usable solution), 'infeasible' (certified, safe to prune), or 'unknown' (no certificate -- caller must NOT prune).
        if remaining_time <= 0:
            return 'unknown'

        if not self.set_node_params(lambdas_lb, lambdas_ub, beta_lb, beta_ub, gamma_box=gamma_box):
            return 'infeasible'

        self.M.setSolverParam("optimizerMaxTime", remaining_time)

        obj_cut = None
        if global_lb is not None and global_lb != -float('inf'):
            obj_cut = self.M.constraint(self.obj_expr, Domain.greaterThan(global_lb))

        try:
            self.M.solve()
            status = self.M.getProblemStatus()
        except Exception:
            status = None
        finally:
            if obj_cut is not None:
                obj_cut.remove()

        if status in [ProblemStatus.PrimalAndDualFeasible, ProblemStatus.PrimalFeasible]:
            return 'ok'
        if status == ProblemStatus.PrimalInfeasible:
            return 'infeasible'
        return 'unknown'

    def set_node_params(self, lambdas_lb, lambdas_ub, beta_lb, beta_ub, gamma_box=None):
        self.p_lambdas_lb.setValue(lambdas_lb)
        self.p_lambdas_ub.setValue(lambdas_ub)
        self.p_beta_lb.setValue(beta_lb)
        self.p_beta_ub.setValue(beta_ub)

        qc_ub_a, qc_ub_b, qc_lb_a, qc_lb_b, q_plb, q_pub = self._persp_cut_coeffs(lambdas_lb, lambdas_ub, beta_lb, beta_ub)
        self.p_qc_ub_a.setValue(qc_ub_a.ravel())
        self.p_qc_ub_b.setValue(qc_ub_b.ravel())
        for t in range(3):
            self.p_qc_lb_a[t].setValue(qc_lb_a[t].ravel())
            self.p_qc_lb_b[t].setValue(qc_lb_b[t].ravel())

        gamma_lb_arr, gamma_ub_arr = self.compute_gamma_bounds(lambdas_lb, lambdas_ub, beta_lb, beta_ub)
        if gamma_box is not None:
            gamma_lb_arr = np.maximum(gamma_lb_arr, np.asarray(gamma_box[0], dtype=float))
            gamma_ub_arr = np.minimum(gamma_ub_arr, np.asarray(gamma_box[1], dtype=float))
            if np.any(gamma_lb_arr > gamma_ub_arr + 1e-9):
                return False
            gamma_ub_arr = np.maximum(gamma_ub_arr, gamma_lb_arr)
        self._last_gamma_box = (gamma_lb_arr, gamma_ub_arr)
        self.p_gamma_lb.setValue(gamma_lb_arr.ravel())
        self.p_gamma_ub.setValue(gamma_ub_arr.ravel())

        zg_lb, zg_ub = self.compute_z_bounds_from_gamma(gamma_lb_arr, gamma_ub_arr)
        z_lb, z_ub, q_lb_arr, q_ub_arr = self.compute_zq_bounds(lambdas_lb, lambdas_ub, beta_lb, beta_ub,
                                                                q_floor=q_plb, q_cap=q_pub,
                                                                z_floor=zg_lb, z_cap=zg_ub)
        self.p_z_lb.setValue(z_lb.flatten())
        self.p_z_ub.setValue(z_ub.flatten())

        self.p_q_lb.setValue(q_lb_arr.flatten())
        self.p_q_ub.setValue(q_ub_arr.flatten())

        # Utility cuts: x_j'gamma_l = u_j/lambda_l
        if self._util_cut_indices:
            util_ub_all = self._last_util_bounds[1]
            lam_lb_v = np.asarray(lambdas_lb, dtype=float)[self._uc_l]
            lam_ub_v = np.asarray(lambdas_ub, dtype=float)[self._uc_l]
            u_v = util_ub_all[self._uc_n, self._uc_j]
            self.p_util_ub.setValue(np.maximum(u_v / lam_lb_v, u_v / lam_ub_v))

        lambdas_lb_arr = np.array(lambdas_lb)
        lambdas_ub_arr = np.array(lambdas_ub)

        self.p_rhs_mc1_beta.setValue((gamma_lb_arr * lambdas_lb_arr[:, None]).ravel())
        self.p_rhs_mc2_beta.setValue((gamma_ub_arr * lambdas_ub_arr[:, None]).ravel())
        self.p_rhs_mc3_beta.setValue((gamma_ub_arr * lambdas_lb_arr[:, None]).ravel())
        self.p_rhs_mc4_beta.setValue((gamma_lb_arr * lambdas_ub_arr[:, None]).ravel())

        self.p_rhs_mc1_q.setValue((z_lb * lambdas_lb_arr[None, :]).ravel())
        self.p_rhs_mc2_q.setValue((z_ub * lambdas_ub_arr[None, :]).ravel())
        self.p_rhs_mc3_q.setValue((z_ub * lambdas_lb_arr[None, :]).ravel())
        self.p_rhs_mc4_q.setValue((z_lb * lambdas_ub_arr[None, :]).ravel())
        return True

    def get_results(self):
        primal = self.M.primalObjValue()
        try:
            ub = max(primal, self.M.dualObjValue())
        except Exception:
            ub = primal + self.gap * max(1.0, abs(primal))
        return self.lambdas.level(), self.beta.level(), self.q.level(), self.z.level(), self.gamma.level(), ub

    def dispose(self):
        self.M.dispose()

    def run_beta_obbt(self, global_lb, current_beta_lb, current_beta_ub, time_limit,
                      budget=None):
        if global_lb == -float('inf'):
            return current_beta_lb, current_beta_ub

        obj_cut = self.M.constraint(self.obj_expr, Domain.greaterThan(global_lb))
        new_beta_lb = list(current_beta_lb)
        new_beta_ub = list(current_beta_ub)
        self.M.setSolverParam("optimizerMaxTime", time_limit)

        B = self.data.nAttributes
        if budget is None or budget >= B:
            coords = range(B)
        else:
            coords = [(self._beta_obbt_cursor + k) % B for k in range(budget)]
            self._beta_obbt_cursor = (self._beta_obbt_cursor + budget) % B

        try:
            beta_level = np.array(self.beta.level())
        except Exception:
            beta_level = None

        for i in coords:
            w = new_beta_ub[i] - new_beta_lb[i]
            if w <= 1e-4:
                continue
            if not (beta_level is not None and beta_level[i] <= new_beta_lb[i] + 0.05 * w):
                self.M.objective(ObjectiveSense.Minimize, self.beta.index(i))
                try:
                    self.M.solve()
                    if self.M.getProblemStatus() == ProblemStatus.PrimalAndDualFeasible:
                        bound = min(self.M.dualObjValue(), self.beta.level()[i])
                        new_beta_lb[i] = max(new_beta_lb[i], bound)
                except Exception:
                    pass

            if not (beta_level is not None and beta_level[i] >= new_beta_ub[i] - 0.05 * w):
                self.M.objective(ObjectiveSense.Maximize, self.beta.index(i))
                try:
                    self.M.solve()
                    if self.M.getProblemStatus() == ProblemStatus.PrimalAndDualFeasible:
                        bound = max(self.M.dualObjValue(), self.beta.level()[i])
                        new_beta_ub[i] = min(new_beta_ub[i], bound)
                except Exception:
                    pass

        obj_cut.remove()
        self.M.objective(ObjectiveSense.Maximize, self.obj_expr)
        return new_beta_lb, new_beta_ub

    def run_lambda_obbt(self, global_lb, current_lambda_lb, current_lambda_ub, time_limit):
        if global_lb == -float('inf'):
            return current_lambda_lb, current_lambda_ub

        obj_cut = self.M.constraint(self.obj_expr, Domain.greaterThan(global_lb))
        new_lambda_lb = list(current_lambda_lb)
        new_lambda_ub = list(current_lambda_ub)
        self.M.setSolverParam("optimizerMaxTime", time_limit)

        try:
            lam_level = np.array(self.lambdas.level())
        except Exception:
            lam_level = None

        for n in range(self.data.nNests):
            # Singleton nests have lambda pinned to [1, 1] -- OBBT can avoid them, so skip those two wasted solves.
            if len(self.data.nests[n]) == 1:
                continue
            w = new_lambda_ub[n] - new_lambda_lb[n]
            if w <= 1e-4:
                continue
            # Level filter: a side already attained by the node solution cannot be tightened.
            if not (lam_level is not None and lam_level[n] <= new_lambda_lb[n] + 0.05 * w):
                self.M.objective(ObjectiveSense.Minimize, self.lambdas.index(n))
                try:
                    self.M.solve()
                    if self.M.getProblemStatus() == ProblemStatus.PrimalAndDualFeasible:
                        bound = min(self.M.dualObjValue(), self.lambdas.level()[n])
                        new_lambda_lb[n] = max(new_lambda_lb[n], bound)
                except Exception:
                    pass

            if not (lam_level is not None and lam_level[n] >= new_lambda_ub[n] - 0.05 * w):
                self.M.objective(ObjectiveSense.Maximize, self.lambdas.index(n))
                try:
                    self.M.solve()
                    if self.M.getProblemStatus() == ProblemStatus.PrimalAndDualFeasible:
                        bound = max(self.M.dualObjValue(), self.lambdas.level()[n])
                        new_lambda_ub[n] = min(new_lambda_ub[n], bound)
                except Exception:
                    pass

        obj_cut.remove()
        self.M.objective(ObjectiveSense.Maximize, self.obj_expr)
        return new_lambda_lb, new_lambda_ub

    def run_gamma_obbt(self, global_lb, current_gamma_lb, current_gamma_ub, time_limit):
        # Tightening gamma: z-bounds follow the gamma box directly.
        if global_lb == -float('inf'):
            return current_gamma_lb, current_gamma_ub

        obj_cut = self.M.constraint(self.obj_expr, Domain.greaterThan(global_lb))
        new_lb = np.array(current_gamma_lb, dtype=float)
        new_ub = np.array(current_gamma_ub, dtype=float)
        self.M.setSolverParam("optimizerMaxTime", time_limit)

        try:
            gam_level = np.array(self.gamma.level()).reshape(self.data.nNests, self.data.nAttributes)
        except Exception:
            gam_level = None

        for l in range(self.data.nNests):
            for b in range(self.data.nAttributes):
                w = new_ub[l, b] - new_lb[l, b]
                if w <= 1e-4:
                    continue

                if not (gam_level is not None and gam_level[l, b] <= new_lb[l, b] + 0.05 * w):
                    self.M.objective(ObjectiveSense.Minimize, self.gamma.index([l, b]))
                    try:
                        self.M.solve()
                        if self.M.getProblemStatus() == ProblemStatus.PrimalAndDualFeasible:
                            level = np.array(self.gamma.level()).reshape(self.data.nNests, self.data.nAttributes)[l, b]
                            bound = min(self.M.dualObjValue(), level)
                            new_lb[l, b] = max(new_lb[l, b], bound)
                    except Exception:
                        pass

                if not (gam_level is not None and gam_level[l, b] >= new_ub[l, b] - 0.05 * w):
                    self.M.objective(ObjectiveSense.Maximize, self.gamma.index([l, b]))
                    try:
                        self.M.solve()
                        if self.M.getProblemStatus() == ProblemStatus.PrimalAndDualFeasible:
                            level = np.array(self.gamma.level()).reshape(self.data.nNests, self.data.nAttributes)[l, b]
                            bound = max(self.M.dualObjValue(), level)
                            new_ub[l, b] = min(new_ub[l, b], bound)
                    except Exception:
                        pass

        obj_cut.remove()
        self.M.objective(ObjectiveSense.Maximize, self.obj_expr)
        return new_lb, new_ub

    def analytic_ub_estimate(self, lambdas_lb, lambdas_ub, beta_lb, beta_ub, gamma_box=None):
        lam_lb_a = np.asarray(lambdas_lb, dtype=float)
        lam_ub_a = np.asarray(lambdas_ub, dtype=float)
        util_lb_all, util_ub_all = self._util_bounds(beta_lb, beta_ub)

        z_lb, z_ub = self.compute_z_bounds(lambdas_lb, lambdas_ub, beta_lb, beta_ub)
        if gamma_box is not None:
            zg_lb, zg_ub = self.compute_z_bounds_from_gamma(gamma_box[0], gamma_box[1])
            z_lb = np.maximum(z_lb, zg_lb)
            z_ub = np.minimum(z_ub, zg_ub)
            z_ub = np.maximum(z_ub, z_lb)

        lam_lb_row = lam_lb_a[None, :]
        lam_ub_row = lam_ub_a[None, :]
        q_lb = np.minimum.reduce([lam_lb_row*z_lb, lam_lb_row*z_ub, lam_ub_row*z_lb, lam_ub_row*z_ub])

        N = self.data.nIndividuals
        L = self.data.nNests
        active_T = self._active_nl.T  # (N, L)

        # Perspective interval per (n,l): max_j u_j <= q <= max_j u_j + lam*logK
        umax_lb = np.stack([np.max(np.where(self._nest_mask[l], util_lb_all, -np.inf), axis=1) for l in range(L)], axis=1)
        umax_ub = np.stack([np.max(np.where(self._nest_mask[l], util_ub_all, -np.inf), axis=1) for l in range(L)], axis=1)
        q_lb = np.where(active_T, np.maximum(q_lb, umax_lb), q_lb)
        q_pub = np.where(active_T, umax_ub + lam_ub_a[None, :] * self._log_size.T, 1e6)

        # y >= lse over the valid nests of q_lb
        y_vals = np.where(active_T, q_lb, -np.inf)
        y_lb, _ = self._masked_lse(y_vals)

        chosen_j = self._chosen_arr
        m_nest = self._chosen_nest_arr
        rows = self._arangeN
        lam_lb_m = lam_lb_a[m_nest]
        lam_ub_m = lam_ub_a[m_nest]

        # Bound A: obj_n = q_m + (u_c/lam - z_m) - y with the joint bound u_c/lam - z <= (u_c - max_j u_j)/lam <= 0
        delta_ub = np.minimum(0.0, util_ub_all[rows, chosen_j] - umax_lb[rows, m_nest])
        bound_a = q_pub[rows, m_nest] + delta_ub / lam_ub_m - y_lb

        # Bound B: classic interval split of (lam-1)z + u_c/lam - y.
        znl_lb = z_lb[rows, m_nest]
        znl_ub = z_ub[rows, m_nest]
        z_term_ub = np.maximum.reduce([(lam_lb_m-1)*znl_lb, (lam_lb_m-1)*znl_ub,
                                       (lam_ub_m-1)*znl_lb, (lam_ub_m-1)*znl_ub])
        u_ub_j = util_ub_all[rows, chosen_j]
        u_lb_j = util_lb_all[rows, chosen_j]
        inv_lam_term_ub = np.maximum.reduce([u_ub_j / lam_lb_m, u_ub_j / lam_ub_m,
                                             u_lb_j / lam_lb_m, u_lb_j / lam_ub_m])
        bound_b = z_term_ub + inv_lam_term_ub - y_lb

        per_n = np.minimum(0.0, np.minimum(bound_a, bound_b))
        w = getattr(self.data, 'weights', None)
        if w is not None:
            per_n = per_n * w
        return float(np.sum(per_n))

    def run_rcbt(self, upper_bound, prune_limit):
        gap_room = upper_bound - prune_limit
        if gap_room <= 0:
            return None

        L, B = self.data.nNests, self.data.nAttributes
        gam_lb_cur, gam_ub_cur = self._last_gamma_box
        fallback = (list(self.p_lambdas_lb.getValue()), list(self.p_lambdas_ub.getValue()),
                    list(self.p_beta_lb.getValue()), list(self.p_beta_ub.getValue()),
                    gam_lb_cur.copy(), gam_ub_cur.copy())
        try:
            if self.M.getProblemStatus() != ProblemStatus.PrimalAndDualFeasible:
                return fallback

            lam_val = np.array(self.lambdas.level())
            bet_val = np.array(self.beta.level())
            gam_val = np.array(self.gamma.level()).reshape(L, B)
            lam_lb  = list(self.p_lambdas_lb.getValue())
            lam_ub  = list(self.p_lambdas_ub.getValue())
            bet_lb  = list(self.p_beta_lb.getValue())
            bet_ub  = list(self.p_beta_ub.getValue())
            gam_lb  = gam_lb_cur.copy()
            gam_ub  = gam_ub_cur.copy()

            d_lam_lb = np.array(self.lambdas_lb_c.dual())
            d_lam_ub = np.array(self.lambdas_ub_c.dual())
            d_bet_lb = np.array(self.beta_lb_c.dual())
            d_bet_ub = np.array(self.beta_ub_c.dual())
            d_gam_lb = np.abs(np.array(self.gamma_lb_c.dual()).reshape(L, B))
            d_gam_ub = np.abs(np.array(self.gamma_ub_c.dual()).reshape(L, B))

            EPS = 1e-4
            for l in range(self.data.nNests):
                if abs(d_lam_lb[l]) > EPS:
                    lam_ub[l] = min(lam_ub[l], lam_val[l] + gap_room / abs(d_lam_lb[l]))
                if abs(d_lam_ub[l]) > EPS:
                    lam_lb[l] = max(lam_lb[l], lam_val[l] - gap_room / abs(d_lam_ub[l]))

            for b in range(self.data.nAttributes):
                if abs(d_bet_lb[b]) > EPS:
                    bet_ub[b] = min(bet_ub[b], bet_val[b] + gap_room / abs(d_bet_lb[b]))
                if abs(d_bet_ub[b]) > EPS:
                    bet_lb[b] = max(bet_lb[b], bet_val[b] - gap_room / abs(d_bet_ub[b]))

            mask_lb = d_gam_lb > EPS
            gam_ub = np.where(mask_lb, np.minimum(gam_ub, gam_val + gap_room / np.maximum(d_gam_lb, EPS)), gam_ub)
            mask_ub = d_gam_ub > EPS
            gam_lb = np.where(mask_ub, np.maximum(gam_lb, gam_val - gap_room / np.maximum(d_gam_ub, EPS)), gam_lb)

            if (any(lam_lb[l] > lam_ub[l] + EPS for l in range(self.data.nNests)) or
                    any(bet_lb[b] > bet_ub[b] + EPS for b in range(self.data.nAttributes)) or
                    np.any(gam_lb > gam_ub + EPS)):
                return None

            return lam_lb, lam_ub, bet_lb, bet_ub, gam_lb, gam_ub

        except Exception:
            return fallback

class BnBSolver:
    def __init__(self):
        self.data = None
        self.time_limit = 3600
        self.time_to_solve = 0
        self.nodes_explored = 0
        self.best_found_beta = None
        self.best_found_lambdas = None
        self.global_lb = -float('inf')
        self.gap = 1e-2
        self.scipy_best_obj = 0
        self.scipy_median_obj = 0
        self.scipy_worst_obj = 0
        self._attr_arr = None
        self._chosen_j = None
        self._in_nest = None
        self.num_improvements = 0
        self.final_ub = float('inf')
        self.final_gap = float('inf')

    def prune_threshold(self):
        # Prune a node iff its UB cannot beat the incumbent by more than the relative tolerance: (ub - lb)/|ub| <= gap.
        lb = self.global_lb
        if lb == -float('inf'):
            return -float('inf')
        if lb < 0:
            return lb / (1.0 + self.gap)
        return lb / (1.0 - self.gap) if self.gap < 1.0 else lb

    def cache_data_arrays(self):
        if self._attr_arr is None:
            self._attr_arr = np.array(self.data.attributes)
            self._chosen_j = np.array(self.data.choice_alternatives)
            self._in_nest = np.array(self.data.in_nest)
            w = getattr(self.data, 'weights', None)
            self._w = np.asarray(w, dtype=float) if w is not None else np.ones(self.data.nIndividuals)

            N, L = self.data.nIndividuals, self.data.nNests
            self._active_mask = np.zeros((N, L), dtype=bool)
            for l in range(L):
                for n in range(N):
                    if self.data.join_nest_choice_set[l][n]:
                        self._active_mask[n, l] = True

    def calculate_objective(self, lambdas, beta):
        self.cache_data_arrays()
        lambdas = np.array(lambdas)
        beta = np.array(beta)
        N = self.data.nIndividuals
        L = self.data.nNests

        utilities = np.tensordot(self._attr_arr, beta, axes=(2, 0))

        I = np.full((N, L), -np.inf)
        for l in range(L):
            lam = lambdas[l]
            for n in range(N):
                choices = self.data.join_nest_choice_set[l][n]
                if choices:
                    scaled = utilities[n, choices] / lam
                    m = np.max(scaled)
                    I[n, l] = m + np.log(np.sum(np.exp(scaled - m)))

        log_likelihood = 0.0
        for n in range(N):
            chosen_alt = self._chosen_j[n]
            chosen_nest = self._in_nest[chosen_alt]
            lam_chosen = lambdas[chosen_nest]

            valid = [l for l in range(L) if self.data.join_nest_choice_set[l][n]]
            nest_terms = lambdas[valid] * I[n, valid]
            max_nest = np.max(nest_terms)
            log_P_l = (lam_chosen * I[n, chosen_nest]) - (max_nest + np.log(np.sum(np.exp(nest_terms - max_nest))))
            log_P_j_given_l = utilities[n, chosen_alt] / lam_chosen - I[n, chosen_nest]
            log_likelihood += self._w[n] * (log_P_l + log_P_j_given_l)

        return log_likelihood

    def save_solution(self, name, dataset):
        os.makedirs(f"/data/{dataset}", exist_ok=True)
        path = f"/solution/NQR/BnB/{dataset}/{name}.txt"
        with open(path, 'w') as f:
            f.write("%.7f %.7f %.7f %.3f %d %d\n" % (self.global_lb, self.scipy_best_obj, self.final_gap, self.time_to_solve, self.nodes_explored, self.num_improvements))
            if self.best_found_lambdas is not None and self.best_found_beta is not None:
                for l in range(self.data.nNests):
                    if len(self.data.nests[l]) == 1:
                        self.best_found_lambdas[l] = 1.0
                for b in self.best_found_beta:
                    f.write("%.7f " % b)
                f.write("\n")
                for lv in self.best_found_lambdas:
                    f.write("%.7f " % lv)
            else:
                f.write("No valid solution found.\n")
    
        # os.makedirs(f"/solution/NQR/Trust-constr/{dataset}", exist_ok=True)
        # path = f"/solution/NQR/Trust-constr/{dataset}/{name}.txt"
        # with open(path, 'w') as f:
        #     f.write("%.7f %.7f %.7f\n" % (self.scipy_best_obj, self.scipy_worst_obj, self.scipy_median_obj))
        #     if self.best_found_lambdas is not None and self.best_found_beta is not None:
        #         # Enforce the invariant: a singleton nest's lambda is
        #         # unidentified, so report it as 1 regardless of code path.
        #         for l in range(self.data.nNests):
        #             if len(self.data.nests[l]) == 1:
        #                 self.best_found_lambdas[l] = 1.0
        #         for b in self.best_found_beta:
        #             f.write("%.7f " % b)
        #         f.write("\n")
        #         for lv in self.best_found_lambdas:
        #             f.write("%.7f " % lv)
        #     else:
        #         f.write("No valid solution found.\n")

    def select_branch_variable(self, lambdas_lb_n, lambdas_ub_n, z_lb_arr, z_ub_arr,
                               lambdas_val, beta_val, q_val, z_val, gamma_val):
        # Branch on lambda only; beta/gamma are handled by bound tightening (OBBT/RCBT/FBBT).
        # Score = width_lam * total z-range
        lam_lb = np.asarray(lambdas_lb_n)
        lam_ub = np.asarray(lambdas_ub_n)
        lam_w = lam_ub - lam_lb
        lam_ratio = lam_ub / np.maximum(lam_lb, 1e-12)

        z_range = np.where(self._active_mask, z_ub_arr - z_lb_arr, 0.0)
        scores = lam_w * z_range.sum(axis=0)
        branchable = (~self.single_alt_mask) & ((lam_w > 1e-4) | (lam_ratio > 1.0 + 1e-4))
        if not np.any(branchable):
            return None, 0.0
        scores[~branchable] = -float('inf')

        if q_val is not None:
            q_mat = np.array(q_val).reshape(self.data.nIndividuals, self.data.nNests)
            z_mat = np.array(z_val).reshape(self.data.nIndividuals, self.data.nNests)
            gamma_mat = np.array(gamma_val).reshape(self.data.nNests, self.data.nAttributes)
            lam_arr = np.array(lambdas_val)
            beta_arr = np.array(beta_val)
            q_viol = np.abs(q_mat - lam_arr[None, :] * z_mat)
            beta_viol = np.abs(beta_arr[None, :] - lam_arr[:, None] * gamma_mat)
            max_viol = max(float(np.max(q_viol)), float(np.max(beta_viol)))
        else:
            max_viol = float('inf')

        return int(np.argmax(scores)), max_viol

    def refine_lambda_local(self, lb_solver, center_lams, passes=3, probe_time=10):
        log_lo = np.log10(lambda_lower_bound)
        log_hi = np.log10(lambda_upper_bound)
        L = self.data.nNests

        best = (-float('inf'), None, None)
        center = np.asarray(center_lams, dtype=float)
        half = 0.3
        for _ in range(passes):
            axes = []
            for l in range(L):
                if self.single_alt_mask[l]:
                    axes.append(np.array([1.0]))
                else:
                    c = np.log10(np.clip(center[l], lambda_lower_bound, lambda_upper_bound))
                    axes.append(10.0 ** np.linspace(max(log_lo, c - half), min(log_hi, c + half), 5))
            for lams in itertools.product(*axes):
                lams = np.where(self.single_alt_mask, 1.0, np.asarray(lams, dtype=float)).tolist()
                if lb_solver.solve_node(lams, probe_time):
                    bet = lb_solver.get_results()
                    obj = self.calculate_objective(lams, bet)
                    if np.isfinite(obj) and obj > best[0]:
                        best = (obj, lams, np.array(bet))
            if best[1] is not None:
                center = np.asarray(best[1], dtype=float)
            half *= 0.5
        return best

    def try_improve_incumbent(self, lb_solver, lams, bets, obj):
        inc_l = [float(x) for x in np.asarray(lams).ravel()]
        inc_b = [float(x) for x in np.asarray(bets).ravel()]
        inc_obj = obj

        ref_obj, ref_l, ref_b = self.refine_lambda_local(lb_solver, inc_l)
        if ref_l is not None and ref_obj > inc_obj:
            inc_obj = ref_obj
            inc_l = [float(x) for x in ref_l]
            inc_b = [float(x) for x in ref_b]

        pol_l, pol_b, _, _, _ = self.solve_by_scipy(
            (lambda_lower_bound, lambda_upper_bound),
            (beta_lower_bound, beta_upper_bound),
            x0=np.concatenate([np.asarray(inc_l), np.asarray(inc_b)]))
        if pol_l is not None:
            pol_obj = self.calculate_objective(pol_l, pol_b)
            if np.isfinite(pol_obj) and pol_obj > inc_obj:
                inc_obj = pol_obj
                inc_l, inc_b = list(pol_l), list(pol_b)

        self.global_lb = inc_obj
        self.best_found_lambdas = inc_l
        self.best_found_beta = inc_b
        self.num_improvements += 1
        self._last_improve_node = self.nodes_explored
        if getattr(self, 'trace', None) is not None:
            self.trace.append((time.time() - self._t0, inc_obj,
                               getattr(self, '_cur_ub', float('inf'))))
        return inc_obj

    def point_box_certified_ub(self, lb_solver, ub_solver, lambdas_lb, lambdas_ub, beta_lb, beta_ub, gamma_box=None):
        self.cache_data_arrays()
        lam_lb = np.asarray(lambdas_lb, dtype=float)
        lam_ub = np.asarray(lambdas_ub, dtype=float)
        lam_mid = np.where(self.single_alt_mask, 1.0, 0.5 * (lam_lb + lam_ub))
        if not lb_solver.solve_node(lam_mid.tolist(), 10):
            return None
        try:
            if lb_solver.M.getProblemStatus() != ProblemStatus.PrimalAndDualFeasible:
                return None
            g_hat = float(lb_solver.M.dualObjValue())
        except Exception:
            return None

        # |dLL_n/dlam_l| <= Imax + U/lam (all nests) + 1{l = chosen nest} * (Imax + (U + U_c)/lam^2), from I' = -E[u]/lam^2, |lam-1| <= 1,
        # softmax weights in [0,1]. Danskin: g inherits the same constant.
        u_lb_all, u_ub_all = ub_solver._util_bounds(beta_lb, beta_ub)
        umax = np.maximum(np.abs(u_lb_all), np.abs(u_ub_all))
        z_lb, z_ub = ub_solver.compute_z_bounds(lambdas_lb, lambdas_ub, beta_lb, beta_ub)
        if gamma_box is not None:
            zg_lb, zg_ub = ub_solver.compute_z_bounds_from_gamma(gamma_box[0], gamma_box[1])
            z_lb = np.maximum(z_lb, zg_lb)
            z_ub = np.minimum(z_ub, zg_ub)
            z_ub = np.maximum(z_ub, z_lb)
        Imax = np.maximum(np.abs(z_lb), np.abs(z_ub))
        L = self.data.nNests
        U_nl = np.stack([np.max(np.where(ub_solver._nest_mask[l], umax, 0.0), axis=1) for l in range(L)], axis=1)
        U_c = umax[ub_solver._arangeN, ub_solver._chosen_arr]
        m_nest = ub_solver._chosen_nest_arr
        lam_safe = np.maximum(lam_lb, 1e-9)
        widths = lam_ub - lam_lb

        cert = g_hat
        for l in range(L):
            if self.single_alt_mask[l] or widths[l] <= 0:
                continue
            is_m = (m_nest == l)
            K_l = np.sum(self._w * (Imax[:, l] + U_nl[:, l] / lam_safe[l]
                                    + is_m * (Imax[:, l] + (U_nl[:, l] + U_c) / lam_safe[l]**2)))
            cert += float(K_l) * float(widths[l])
        return cert

    def cheap_ub_prune(self, ub_solver, l_lb, l_ub, b_lb, b_ub, prune_limit, gamma_box=None):
        try:
            ub_est = ub_solver.analytic_ub_estimate(l_lb, l_ub, b_lb, b_ub, gamma_box=gamma_box)
            return ub_est <= prune_limit
        except Exception:
            return False
        
    def pin_single_alt(self, lam_lb, lam_ub):
        lb = np.array(lam_lb);  ub = np.array(lam_ub)
        lb[self.single_alt_mask] = 1.0
        ub[self.single_alt_mask] = 1.0
        return lb.tolist(), ub.tolist()

    def branch_and_bound(self, name=None, dataset=None):
        node_queue = []
        counter    = 0
        self.nodes_explored = 0
        self.trace = []            # anytime (time, LB, UB) log for convergence plots
        self._discarded_ub = -float('inf')
        self._last_improve_node = 0
        self.cache_data_arrays()

        ub_solver = UpperBoundSolver(self.data, self.gap)
        lb_solver = LowerBoundSolver(self.data, self.gap)

        rel_gap_tol = min(1e-4, max(self.gap * 1e-2, 1e-8))
        feas_tol = min(1e-7, max(self.gap * 1e-4, 1e-9))
        ub_solver.M.setSolverParam("intpntCoTolRelGap", rel_gap_tol)
        ub_solver.M.setSolverParam("intpntCoTolPfeas", feas_tol)
        ub_solver.M.setSolverParam("intpntCoTolDfeas", feas_tol)

        beta_lb_n = [beta_lower_bound] * self.data.nAttributes
        beta_ub_n = [beta_upper_bound] * self.data.nAttributes

        self.single_alt_mask = np.array([len(nest) == 1 for nest in self.data.nests])

        lambdas_lb_n = np.where(self.single_alt_mask, 1.0, lambda_lower_bound).tolist()
        lambdas_ub_n = np.where(self.single_alt_mask, 1.0, lambda_upper_bound).tolist()


        self.best_found_lambdas = [0.5] * self.data.nNests
        lb_solver.solve_node(self.best_found_lambdas, 10)
        self.best_found_beta = lb_solver.get_results()
        self.global_lb = self.calculate_objective(self.best_found_lambdas, self.best_found_beta)

        print(f"  Warm-start objective = {self.global_lb:.4f}")

        start_time = time.time()
        self._t0 = start_time
        self._cur_ub = float('inf')

        gam_lb_n, gam_ub_n = ub_solver.compute_gamma_bounds(lambdas_lb_n, lambdas_ub_n, beta_lb_n, beta_ub_n)
        heapq.heappush(node_queue, (-float("inf"), 0, counter, (lambdas_lb_n, lambdas_ub_n, beta_lb_n, beta_ub_n, gam_lb_n, gam_ub_n, 0, None)))

        OBBT_DEPTH_LIMIT = 3
        STRONG_BRANCH_DEPTH = 3
        NODE_TIME_LIMIT = 60
        FBBT_MAX_ITERS = 3
        FINISHING_FRACTION = 0.9

        def log(prefix, node_id, reason, elapsed):
            print(f"{prefix} Node {node_id:5d} | {reason:<47} | Best: {self.global_lb:10.4f} "
                f"| Time: {elapsed:7.2f}s | Queue: {len(node_queue):5d} | Impr: {self.num_improvements}")

        def certified_ub():
            # Certified global upper bound
            thr = self.prune_threshold()
            remaining_ub = -float('inf')
            do_sweep = len(node_queue) <= 20000
            for (k, _, _, nd) in node_queue:
                key_ub = -k
                if key_ub <= thr:
                    continue
                if do_sweep:
                    s_ll, s_lu, s_bl, s_bu, s_gl, s_gu, _sd, _sc = nd
                    try:
                        est = ub_solver.analytic_ub_estimate(s_ll, s_lu, s_bl, s_bu, gamma_box=(s_gl, s_gu))
                        key_ub = min(key_ub, est)
                    except Exception:
                        pass
                remaining_ub = max(remaining_ub, key_ub)
            return max(thr, remaining_ub, self._discarded_ub)

        tl_checkpointed = False

        while node_queue:
            neg_ub_key, neg_depth, node_id, node = heapq.heappop(node_queue)
            prune_limit = self.prune_threshold()

            if -neg_ub_key <= prune_limit:
                continue

            # At the time limit: write a checkpoint solution file with the certified bound at that moment,
            # then KEEP RUNNING until the queue is empty (the final file is written at the end as usual).
            if (not tl_checkpointed) and time.time() - start_time > self.time_limit:
                tl_checkpointed = True
                heapq.heappush(node_queue, (neg_ub_key, neg_depth, node_id, node))
                self.final_ub = certified_ub()
                self.final_gap = 100.0 * (self.final_ub - self.global_lb) / max(abs(self.final_ub), 1e-9)
                self.time_to_solve = time.time() - start_time
                if name is not None and dataset is not None:
                    self.save_solution(f"{name}_timelimit", dataset)
                print(f"Time limit ({self.time_limit}s) reached: checkpoint saved "
                      f"(Obj = {self.global_lb:.4f}, UB = {self.final_ub:.4f}, Gap = {self.final_gap:.2f}%); "
                      f"continuing until the queue is empty ({len(node_queue)} open nodes).")
                continue
                # break

            self.nodes_explored += 1
            lambdas_lb_n, lambdas_ub_n, beta_lb_n, beta_ub_n, gam_lb_n, gam_ub_n, depth, node_cache = node
            gam_lb_n = np.asarray(gam_lb_n, dtype=float)
            gam_ub_n = np.asarray(gam_ub_n, dtype=float)
            elapsed = time.time() - start_time

            self._cur_ub = max(-neg_ub_key, self._discarded_ub)
            self.trace.append((elapsed, self.global_lb, self._cur_ub))
            finishing = (FINISHING_FRACTION * self.time_limit < elapsed <= self.time_limit)
            proving = (self.nodes_explored - self._last_improve_node) > 50

            # 1. PRE-SOLVE: ITERATIVE FBBT
            fbbt_infeasible = False
            for _ in range(FBBT_MAX_ITERS):
                c_lb, c_ub = ub_solver.compute_gamma_bounds(lambdas_lb_n, lambdas_ub_n, beta_lb_n, beta_ub_n)
                g_lb = np.maximum(c_lb, gam_lb_n)
                g_ub = np.minimum(c_ub, gam_ub_n)
                if np.any(g_lb > g_ub + 1e-9):
                    fbbt_infeasible = True
                    break
                fbbt = aggressive_fbbt(lambdas_lb_n, lambdas_ub_n, beta_lb_n, beta_ub_n, g_lb, g_ub)
                if fbbt is None:
                    fbbt_infeasible = True
                    break

                n_lam_lb, n_lam_ub, n_bet_lb, n_bet_ub, gam_lb_n, gam_ub_n = fbbt
                n_lam_lb, n_lam_ub = self.pin_single_alt(n_lam_lb, n_lam_ub)

                converged = (np.allclose(lambdas_lb_n, n_lam_lb, atol=1e-5) and
                             np.allclose(lambdas_ub_n, n_lam_ub, atol=1e-5) and
                             np.allclose(beta_lb_n, n_bet_lb, atol=1e-5) and
                             np.allclose(beta_ub_n, n_bet_ub, atol=1e-5))
                lambdas_lb_n, lambdas_ub_n = n_lam_lb, n_lam_ub
                beta_lb_n, beta_ub_n = n_bet_lb, n_bet_ub
                if converged:
                    break

            if fbbt_infeasible:
                log(" ", node_id, "Pruned: FBBT infeasibility", elapsed)
                continue

            prune_limit = self.prune_threshold()
            if self.cheap_ub_prune(ub_solver, lambdas_lb_n, lambdas_ub_n, beta_lb_n, beta_ub_n, prune_limit, gamma_box=(gam_lb_n, gam_ub_n)):
                log(" ", node_id, "Pruned: Analytic UB below threshold", elapsed)
                continue

            # 2. MOSEK RELAXATION & RCBT WATERFALL
            cache_used = node_cache is not None
            if cache_used:
                lambdas_val, beta_val, q_val, z_val, gamma_val, upper_bound = node_cache
                upper_bound = min(upper_bound, -neg_ub_key)
                relax_ok = False
                ub_status = 'cached'
            else:
                ub_status = ub_solver.solve_node(lambdas_lb_n, lambdas_ub_n, beta_lb_n, beta_ub_n, NODE_TIME_LIMIT, global_lb=self.global_lb, gamma_box=(gam_lb_n, gam_ub_n))
                if ub_status == 'infeasible':
                    log(" ", node_id, "Pruned: relaxation certified below incumbent", elapsed)
                    continue

            relax_ok = (ub_status == 'ok')
            if relax_ok:
                lambdas_val, beta_val, q_val, z_val, gamma_val, upper_bound = ub_solver.get_results()
            elif cache_used:
                pass
            else:
                q_val = z_val = gamma_val = None
                lambdas_val = 0.5 * (np.asarray(lambdas_lb_n) + np.asarray(lambdas_ub_n))
                beta_val = (0.5 * (np.asarray(beta_lb_n) + np.asarray(beta_ub_n))).tolist()
                try:
                    est = ub_solver.analytic_ub_estimate(lambdas_lb_n, lambdas_ub_n, beta_lb_n, beta_ub_n, gamma_box=(gam_lb_n, gam_ub_n))
                except Exception:
                    est = float('inf')
                upper_bound = min(-neg_ub_key, est)

            lambdas_val = np.clip(np.asarray(lambdas_val, dtype=float), lambda_lower_bound, lambda_upper_bound)
            lambdas_val[self.single_alt_mask] = 1.0
            lambdas_val = lambdas_val.tolist()

            prune_limit = self.prune_threshold()
            if upper_bound <= prune_limit:
                log(" ", node_id, "Pruned: UB within gap of global LB", elapsed)
                continue

            baseline_gap = 100.0 * (upper_bound - self.global_lb) / max(abs(upper_bound), 1e-9)

            rcbt = ub_solver.run_rcbt(upper_bound, prune_limit) if relax_ok else None
            if relax_ok and rcbt is None:
                log(" ", node_id, "Pruned: RCBT proved suboptimality", elapsed)
                continue
            if rcbt is None:
                rcbt = (lambdas_lb_n, lambdas_ub_n, beta_lb_n, beta_ub_n, gam_lb_n, gam_ub_n)

            r_lam_lb, r_lam_ub, r_bet_lb, r_bet_ub, r_gam_lb, r_gam_ub = rcbt
            bounds_changed_by_rcbt = (
                any(r_lam_lb[l] > lambdas_lb_n[l] + 1e-4 for l in range(self.data.nNests)) or
                any(r_lam_ub[l] < lambdas_ub_n[l] - 1e-4 for l in range(self.data.nNests)) or
                any(r_bet_lb[b] > beta_lb_n[b] + 1e-4 for b in range(self.data.nAttributes)) or
                any(r_bet_ub[b] < beta_ub_n[b] - 1e-4 for b in range(self.data.nAttributes)) or
                np.any(np.asarray(r_gam_lb) > gam_lb_n + 1e-4) or
                np.any(np.asarray(r_gam_ub) < gam_ub_n - 1e-4)
            )
            if bounds_changed_by_rcbt:
                lambdas_lb_n, lambdas_ub_n = self.pin_single_alt(r_lam_lb, r_lam_ub)
                beta_lb_n, beta_ub_n = r_bet_lb, r_bet_ub
                gam_lb_n = np.maximum(gam_lb_n, np.asarray(r_gam_lb))
                gam_ub_n = np.minimum(gam_ub_n, np.asarray(r_gam_ub))

                c_lb, c_ub = ub_solver.compute_gamma_bounds(lambdas_lb_n, lambdas_ub_n, beta_lb_n, beta_ub_n)
                g_lb = np.maximum(c_lb, gam_lb_n)
                g_ub = np.minimum(c_ub, gam_ub_n)
                if np.any(g_lb > g_ub + 1e-9):
                    log(" ", node_id, "Pruned: RCBT+FBBT infeasibility", elapsed)
                    continue
                fbbt2 = aggressive_fbbt(lambdas_lb_n, lambdas_ub_n, beta_lb_n, beta_ub_n, g_lb, g_ub)
                if fbbt2 is None:
                    log(" ", node_id, "Pruned: RCBT+FBBT infeasibility", elapsed)
                    continue
                lambdas_lb_n, lambdas_ub_n, beta_lb_n, beta_ub_n, gam_lb_n, gam_ub_n = fbbt2
                lambdas_lb_n, lambdas_ub_n = self.pin_single_alt(lambdas_lb_n, lambdas_ub_n)

                if self.cheap_ub_prune(ub_solver, lambdas_lb_n, lambdas_ub_n, beta_lb_n, beta_ub_n, prune_limit, gamma_box=(gam_lb_n, gam_ub_n)):
                    log(" ", node_id, "Pruned: Analytic UB below threshold post-RCBT", elapsed)
                    continue

            # 3. OBBT (iterated at the root: tighter boxes -> tighter relaxation -> the next round tightens further)
            node_pruned = False
            obbt_rounds = 4 if node_id == 0 else 1
            for _obbt_round in range(obbt_rounds):
                max_lam_width = np.max(np.array(lambdas_ub_n) - np.array(lambdas_lb_n))
                shallow_obbt = (baseline_gap >= 1.0 and depth <= OBBT_DEPTH_LIMIT and max_lam_width > 0.01)
                deep_obbt = (depth > OBBT_DEPTH_LIMIT and baseline_gap <= 2.0)
                if not (node_id == 0 or shallow_obbt or deep_obbt):
                    break

                if cache_used and _obbt_round == 0:
                    if not ub_solver.set_node_params(lambdas_lb_n, lambdas_ub_n, beta_lb_n, beta_ub_n, gamma_box=(gam_lb_n, gam_ub_n)):
                        log(" ", node_id, "Pruned: relaxation certified below incumbent", elapsed)
                        node_pruned = True
                        break

                prev_bet_w = np.asarray(beta_ub_n) - np.asarray(beta_lb_n)
                prev_lam_w = np.asarray(lambdas_ub_n) - np.asarray(lambdas_lb_n)
                prev_gam_w = gam_ub_n - gam_lb_n

                obbt_time = 5.0 if node_id == 0 else (1.0 if deep_obbt else 2.0)
                if node_id == 0:
                    gam_lb_n, gam_ub_n = ub_solver.run_gamma_obbt(self.global_lb, gam_lb_n, gam_ub_n, time_limit=obbt_time)
 
                beta_budget = None if node_id == 0 else 2
                beta_lb_n, beta_ub_n = ub_solver.run_beta_obbt(self.global_lb, beta_lb_n, beta_ub_n, time_limit=obbt_time, budget=beta_budget)
                lam_lb_arr, lam_ub_arr = ub_solver.run_lambda_obbt(self.global_lb, lambdas_lb_n, lambdas_ub_n, time_limit=obbt_time)

                lam_lb_arr, lam_ub_arr = self.guard_lambda_obbt(
                    lam_lb_arr, lam_ub_arr, lambdas_lb_n, lambdas_ub_n, beta_lb_n, beta_ub_n)

                lam_lb_arr = np.array(lam_lb_arr)
                lam_ub_arr = np.array(lam_ub_arr)
                lam_lb_arr[self.single_alt_mask] = 1.0
                lam_ub_arr[self.single_alt_mask] = 1.0
                lambdas_lb_n = lam_lb_arr.tolist()
                lambdas_ub_n = lam_ub_arr.tolist()

                new_bet_w = np.asarray(beta_ub_n) - np.asarray(beta_lb_n)
                new_lam_w = lam_ub_arr - lam_lb_arr
                new_gam_w = gam_ub_n - gam_lb_n
                shrink = max(np.max(prev_bet_w - new_bet_w, initial=0.0),
                             np.max(prev_lam_w - new_lam_w, initial=0.0),
                             np.max(np.minimum(prev_gam_w, 100.0) - np.minimum(new_gam_w, 100.0), initial=0.0))
                if _obbt_round > 0 and shrink < 0.02:
                    break

                c_lb, c_ub = ub_solver.compute_gamma_bounds(lambdas_lb_n, lambdas_ub_n, beta_lb_n, beta_ub_n)
                g_lb = np.maximum(c_lb, gam_lb_n)
                g_ub = np.minimum(c_ub, gam_ub_n)
                if np.any(g_lb > g_ub + 1e-9):
                    log(" ", node_id, "Pruned: OBBT+FBBT infeasibility", elapsed)
                    node_pruned = True
                    break
                fbbt3 = aggressive_fbbt(lambdas_lb_n, lambdas_ub_n, beta_lb_n, beta_ub_n, g_lb, g_ub)
                if fbbt3 is None:
                    log(" ", node_id, "Pruned: OBBT+FBBT infeasibility", elapsed)
                    node_pruned = True
                    break
                lambdas_lb_n, lambdas_ub_n, beta_lb_n, beta_ub_n, gam_lb_n, gam_ub_n = fbbt3
                lambdas_lb_n, lambdas_ub_n = self.pin_single_alt(lambdas_lb_n, lambdas_ub_n)

                ub_status = ub_solver.solve_node(lambdas_lb_n, lambdas_ub_n, beta_lb_n, beta_ub_n, NODE_TIME_LIMIT, global_lb=self.global_lb, gamma_box=(gam_lb_n, gam_ub_n))
                if ub_status == 'infeasible':
                    log(" ", node_id, "Pruned: relaxation below incumbent (OBBT)", elapsed)
                    node_pruned = True
                    break

                if ub_status == 'ok':
                    relax_ok = True
                    lambdas_val, beta_val, q_val, z_val, gamma_val, upper_bound = ub_solver.get_results()
                    lambdas_val = np.clip(np.asarray(lambdas_val, dtype=float), lambda_lower_bound, lambda_upper_bound)
                    lambdas_val[self.single_alt_mask] = 1.0
                    lambdas_val = lambdas_val.tolist()

                    prune_limit = self.prune_threshold()
                    if upper_bound <= prune_limit:
                        log(" ", node_id, "Pruned: UB within gap after OBBT", elapsed)
                        node_pruned = True
                        break
                    baseline_gap = 100.0 * (upper_bound - self.global_lb) / max(abs(upper_bound), 1e-9)

            if node_pruned:
                continue

            # 4. LOCAL LOWER BOUND EVALUATION
            success_lb = (not finishing) and lb_solver.solve_node(lambdas_val, NODE_TIME_LIMIT)
            if success_lb:
                beta_val_lb = lb_solver.get_results()
            else:
                beta_val_lb = np.clip(np.asarray(beta_val, dtype=float), beta_lower_bound, beta_upper_bound)
            lower_bound = self.calculate_objective(lambdas_val, beta_val_lb)

            prefix = " "
            if lower_bound > self.global_lb:
                lower_bound = self.try_improve_incumbent(lb_solver, lambdas_val, beta_val_lb, lower_bound)
                prune_limit = self.prune_threshold()
                prefix = "*"

            rel_gap = 100.0 * (upper_bound - lower_bound) / max(abs(upper_bound), 1e-9)
            if rel_gap <= 100.0 * self.gap:
                log(prefix, node_id, f"Pruned: Internal gap within tolerance", elapsed)
                continue

            if upper_bound <= prune_limit:
                log(prefix, node_id, "Pruned: UB within gap of global LB", elapsed)
                continue

            # 5. BRANCHING
            zg_lb, zg_ub = ub_solver.compute_z_bounds_from_gamma(gam_lb_n, gam_ub_n)
            z_lb_arr, z_ub_arr, _, _ = ub_solver.compute_zq_bounds(lambdas_lb_n, lambdas_ub_n, beta_lb_n, beta_ub_n, z_floor=zg_lb, z_cap=zg_ub)
            idx, max_violation = self.select_branch_variable(lambdas_lb_n, lambdas_ub_n, z_lb_arr, z_ub_arr,
                                                             lambdas_val, beta_val, q_val, z_val, gamma_val)

            if idx is None:
                cert = self.point_box_certified_ub(lb_solver, ub_solver, lambdas_lb_n, lambdas_ub_n,
                                                   beta_lb_n, beta_ub_n, gamma_box=(gam_lb_n, gam_ub_n))
                if cert is not None:
                    upper_bound = min(upper_bound, cert)
                if upper_bound <= prune_limit:
                    log(prefix, node_id, "Pruned: point box certified", elapsed)
                    continue
                self._discarded_ub = max(self._discarded_ub, upper_bound)
                log(prefix, node_id, "Pruned: lambda box refined to tolerance", elapsed)
                continue

            print(f"{prefix} Node {node_id:5d} | LB: {lower_bound:10.4f} | UB: {upper_bound:10.4f} "
                f"| Gap: {rel_gap:7.2f}% | Best: {self.global_lb:10.4f} "
                f"| Time: {elapsed:7.2f}s | Queue: {len(node_queue):5d} | Impr: {self.num_improvements}")

            # Geometric split for wide-ratio intervals
            lo, hi = float(lambdas_lb_n[idx]), float(lambdas_ub_n[idx])
            if lo > 0 and hi / lo > 4.0:
                split = float(np.sqrt(lo * hi))
            else:
                split = 0.5 * (lo + hi)

            left_ll, left_lu = lambdas_lb_n.copy(), lambdas_ub_n.copy()
            left_lu[idx] = split
            right_ll, right_lu = lambdas_lb_n.copy(), lambdas_ub_n.copy()
            right_ll[idx] = split

            for (c_ll, c_lu, c_bl, c_bu) in [(left_ll, left_lu, list(beta_lb_n), list(beta_ub_n)), (right_ll, right_lu, list(beta_lb_n), list(beta_ub_n))]:
                prune_limit = self.prune_threshold()

                c_lb, c_ub = ub_solver.compute_gamma_bounds(c_ll, c_lu, c_bl, c_bu)
                g_lb = np.maximum(c_lb, gam_lb_n)
                g_ub = np.minimum(c_ub, gam_ub_n)
                if np.any(g_lb > g_ub + 1e-9):
                    continue
                child_fbbt = aggressive_fbbt(c_ll, c_lu, c_bl, c_bu, g_lb, g_ub)
                if child_fbbt is None:
                    continue

                l_lb, l_ub, b_lb, b_ub, cg_lb, cg_ub = child_fbbt
                l_lb, l_ub = self.pin_single_alt(l_lb, l_ub)

                try:
                    child_est = ub_solver.analytic_ub_estimate(l_lb, l_ub, b_lb, b_ub, gamma_box=(cg_lb, cg_ub))
                except Exception:
                    child_est = float('inf')
                # The parent's relaxation UB is also valid for the child.
                child_key_ub = min(child_est, upper_bound)
                if child_key_ub <= prune_limit:
                    continue

                child_cache = None
                if depth <= STRONG_BRANCH_DEPTH or finishing or proving:
                    child_status = ub_solver.solve_node(l_lb, l_ub, b_lb, b_ub, NODE_TIME_LIMIT, global_lb=self.global_lb, gamma_box=(cg_lb, cg_ub))
                    if child_status == 'infeasible':
                        continue
                    if child_status == 'ok':
                        child_lam, child_bet, child_q, child_z, child_gam, node_ub = ub_solver.get_results()
                        child_cache = (child_lam, child_bet, child_q, child_z, child_gam, node_ub)

                        child_lam_arr = np.clip(np.array(child_lam), lambda_lower_bound, lambda_upper_bound)
                        child_lam_arr[self.single_alt_mask] = 1.0
                        child_bet_arr = np.clip(np.asarray(child_bet), beta_lower_bound, beta_upper_bound)
                        probe_lb = self.calculate_objective(child_lam_arr.tolist(), child_bet_arr)

                        if probe_lb > self.global_lb:
                            self.try_improve_incumbent(lb_solver, child_lam_arr, child_bet_arr, probe_lb)
                            prune_limit = self.prune_threshold()

                        child_key_ub = min(child_key_ub, node_ub)

                        rcbt_c = ub_solver.run_rcbt(node_ub, prune_limit)
                        if rcbt_c is None:
                            continue
                        r_ll, r_lu, r_bl, r_bu, r_gl, r_gu = rcbt_c
                        l_lb, l_ub = self.pin_single_alt(r_ll, r_lu)
                        b_lb, b_ub = r_bl, r_bu
                        cg_lb = np.maximum(cg_lb, np.asarray(r_gl))
                        cg_ub = np.minimum(cg_ub, np.asarray(r_gu))
                        if np.any(cg_lb > cg_ub + 1e-9):
                            continue
                        c2_lb, c2_ub = ub_solver.compute_gamma_bounds(l_lb, l_ub, b_lb, b_ub)
                        g2_lb = np.maximum(c2_lb, cg_lb)
                        g2_ub = np.minimum(c2_ub, cg_ub)
                        if np.any(g2_lb > g2_ub + 1e-9):
                            continue
                        fb2 = aggressive_fbbt(l_lb, l_ub, b_lb, b_ub, g2_lb, g2_ub)
                        if fb2 is None:
                            continue
                        l_lb, l_ub, b_lb, b_ub, cg_lb, cg_ub = fb2
                        l_lb, l_ub = self.pin_single_alt(l_lb, l_ub)

                if child_key_ub > prune_limit:
                    counter += 1
                    heapq.heappush(node_queue, (-child_key_ub, -(depth+1), counter, (l_lb, l_ub, b_lb, b_ub, cg_lb, cg_ub, depth+1, child_cache)))

        self.final_ub = certified_ub()
        self.final_gap = 100.0 * (self.final_ub - self.global_lb) / max(abs(self.final_ub), 1e-9)
        self.time_to_solve = time.time() - start_time
        # self.trace.append((self.time_to_solve, self.global_lb, self.final_ub))
        # if name is not None and dataset is not None:
            # self._dump_trace(name, dataset)

        ub_solver.dispose()
        lb_solver.dispose()

    def _dump_trace(self, name, dataset):
        # Write the anytime (time, LB, UB) log for convergence plots.
        d = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "solution", "traces", dataset)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"{name}.csv"), "w") as f:
            f.write("time,lb,ub\n")
            for t, lb, ub in self.trace:
                f.write(f"{t:.4f},{lb:.7f},{ub:.7f}\n")

    def _vec_nll(self):
        if getattr(self, '_vec_nll_fn', None) is not None:
            return self._vec_nll_fn
        self.cache_data_arrays()
        N, L = self.data.nIndividuals, self.data.nNests
        attr = self._attr_arr
        chosen = self._chosen_j
        in_nest = np.asarray(self._in_nest)
        arangeN = np.arange(N)
        w_arr = self._w
        masks = np.zeros((L, N, self.data.nAlternatives), dtype=bool)
        for l in range(L):
            for n in range(N):
                for j in self.data.join_nest_choice_set[l][n]:
                    masks[l, n, j] = True

        def nll(beta, lam):
            U = np.tensordot(attr, beta, axes=(2, 0))
            I = np.empty((N, L))
            for l in range(L):
                I[:, l] = logsumexp(np.where(masks[l], U, -np.inf) / lam[l], axis=1)
            log_denom = logsumexp(I * lam[None, :], axis=1)
            nc = in_nest[chosen]
            lam_c = lam[nc]
            return -np.sum(w_arr * ((lam_c - 1.0) * I[arangeN, nc]
                           + U[arangeN, chosen] / lam_c - log_denom))

        self._vec_nll_fn = nll
        return nll

    def _max_ll_fix_lambda(self, n, val, lam_lb, lam_ub, beta_lb, beta_ub):
        nll = self._vec_nll()
        L, Bn = self.data.nNests, self.data.nAttributes
        free = [l for l in range(L) if l != n and not self.single_alt_mask[l]]

        def obj(x):
            lam = np.ones(L)
            lam[n] = val
            for k, l in enumerate(free):
                lam[l] = x[Bn + k]
            return nll(x[:Bn], lam)

        x0 = np.concatenate([np.zeros(Bn),
                             [0.5 * (lam_lb[l] + lam_ub[l]) for l in free]])
        bounds = list(zip(beta_lb, beta_ub)) + [(lam_lb[l], lam_ub[l]) for l in free]
        r = minimize(obj, x0, method='L-BFGS-B', bounds=bounds)
        return -r.fun

    def guard_lambda_obbt(self, new_lb, new_ub, old_lb, old_ub, beta_lb, beta_ub):
        if self.global_lb == -float('inf'):
            return new_lb, new_ub
        new_lb = np.array(new_lb, dtype=float)
        new_ub = np.array(new_ub, dtype=float)
        for n in range(self.data.nNests):
            if self.single_alt_mask[n]:
                continue
            # lower bound was raised: check lambda in [old_lb, new_lb)
            if new_lb[n] > old_lb[n] + 1e-4:
                pts = np.linspace(old_lb[n], new_lb[n], 4)[:-1]
                if any(self._max_ll_fix_lambda(n, float(p), old_lb, old_ub, beta_lb, beta_ub)
                       >= self.global_lb - 1e-4 for p in pts):
                    new_lb[n] = old_lb[n]
            # upper bound was lowered: check lambda in (new_ub, old_ub]
            if new_ub[n] < old_ub[n] - 1e-4:
                pts = np.linspace(new_ub[n], old_ub[n], 4)[1:]
                if any(self._max_ll_fix_lambda(n, float(p), old_lb, old_ub, beta_lb, beta_ub)
                       >= self.global_lb - 1e-4 for p in pts):
                    new_ub[n] = old_ub[n]
        return new_lb.tolist(), new_ub.tolist()

    def auto_beta_bounds(self, n_grid=7, margin=2.0, scratch=100.0,
                         max_grow=4, verbose=True):
        global beta_lower_bound, beta_upper_bound
        L, Bn = self.data.nNests, self.data.nAttributes
        single = np.array([len(self.data.nests[l]) == 1 for l in range(L)])
        id_nests = [l for l in range(L) if not single[l]]
        nll = self._vec_nll()

        def fit_fixed_lambda(lam_val):
            lam = np.where(single, 1.0, lam_val)
            r = minimize(lambda b: nll(b, lam), np.zeros(Bn),
                         method='L-BFGS-B', bounds=[(-scratch, scratch)] * Bn)
            return r.x

        lam_grid = np.unique(np.concatenate([
            [lambda_lower_bound, lambda_upper_bound],
            np.geomspace(lambda_lower_bound, lambda_upper_bound, n_grid)]))

        # Envelope of the per-lambda MLE (each fit is a concave problem -> one start suffices for the unique maximizer).
        peak = np.zeros(Bn)
        for lam_val in lam_grid:
            b = np.abs(fit_fixed_lambda(float(lam_val)))
            if np.any(b > 0.99 * scratch):
                if verbose:
                    print(f"  [auto-beta] a coefficient hit +-{scratch:g} at "
                          f"lambda={lam_val:.4g}: attribute may be unidentified. "
                          f"Keeping manual bounds +-{beta_upper_bound:g}.")
                return
            peak = np.maximum(peak, b)

        # Symmetric box inflated by the margin, then grow-and-certify
        def fit_joint(Bmax):
            def joint_nll(x):
                lam = np.ones(L)
                for k, l in enumerate(id_nests):
                    lam[l] = x[Bn + k]
                return nll(x[:Bn], lam)
            mid = 0.5 * (lambda_lower_bound + lambda_upper_bound)
            x0 = np.concatenate([np.zeros(Bn), [mid] * len(id_nests)])
            r = minimize(joint_nll, x0, method='L-BFGS-B',
                         bounds=[(-Bmax, Bmax)] * Bn
                                + [(lambda_lower_bound, lambda_upper_bound)] * len(id_nests))
            return r.x[:Bn]

        Bmax = float(margin * np.max(peak))
        for _ in range(max_grow):
            beta_lower_bound, beta_upper_bound = -Bmax, Bmax
            if np.max(np.abs(fit_joint(Bmax))) < 0.9 * Bmax:
                break
            Bmax *= 2.0
        if verbose:
            print(f"  [auto-beta] beta box = +-{Bmax:.3f} "
                  f"(peak |beta*| over lambda grid = {np.max(peak):.3f})")

    def solve(self, name, dataset):
        self.nodes_explored = 0
        self.auto_beta_bounds()
        self.branch_and_bound(name, dataset)
        if self.best_found_beta is not None and \
                np.max(np.abs(self.best_found_beta)) > 0.99 * beta_upper_bound:
            print("  [auto-beta] WARNING: optimal beta is on the box edge; "
                  "increase `margin` -- the bound may be cutting the optimum.")
        self.save_solution(name, dataset)
        if np.isfinite(self.final_ub):
            print(f"Final: Obj = {self.global_lb:.4f}, UB = {self.final_ub:.4f}, Gap = {self.final_gap:.2f}%, "
                  f"Time = {self.time_to_solve:.4f}, Nodes = {self.nodes_explored}")
        else:
            print(f"Final: Obj = {self.global_lb:.4f}, Time = {self.time_to_solve:.4f}")

    def solve_by_scipy(self, lambda_bounds, beta_bounds, x0=None, n_starts=5, seed=12345):
        self.cache_data_arrays()
        N = self.data.nIndividuals
        L = self.data.nNests
        B = self.data.nAttributes

        bounds = [(1.0, 1.0) if len(self.data.nests[l]) == 1 else lambda_bounds
                  for l in range(L)] + [beta_bounds] * B
        attr_arr = self._attr_arr
        chosen_j = self._chosen_j
        in_nest = self._in_nest

        def negative_log_likelihood(params):
            lambdas = np.clip(params[:L], 1e-4, 1.0)
            betas = params[L:]
            utilities = np.tensordot(attr_arr, betas, axes=(2, 0))

            I = np.full((N, L), -np.inf)
            for l in range(L):
                lam = lambdas[l]
                for n in range(N):
                    choices = self.data.join_nest_choice_set[l][n]
                    if choices:
                        scaled = utilities[n, choices] / lam
                        m = np.max(scaled)
                        I[n, l] = m + np.log(np.sum(np.exp(scaled - m)))

            ll = 0.0
            for n in range(N):
                chosen_alt = chosen_j[n]
                chosen_nest = in_nest[chosen_alt]
                lam_chosen = lambdas[chosen_nest]
                valid = [l for l in range(L) if self.data.join_nest_choice_set[l][n]]
                nest_terms = lambdas[valid] * I[n, valid]
                max_nest = np.max(nest_terms)
                log_P_l = (lam_chosen * I[n, chosen_nest]) - (max_nest + np.log(np.sum(np.exp(nest_terms - max_nest))))
                log_P_j_given_l = utilities[n, chosen_alt] / lam_chosen - I[n, chosen_nest]
                ll += self._w[n] * (log_P_l + log_P_j_given_l)
            return -ll

        starts = []
        if x0 is not None:
            starts.append(np.asarray(x0, dtype=float))
        else:
            rng = np.random.default_rng(seed)
            for _ in range(max(0, n_starts)):
                rl = rng.uniform(lambda_bounds[0], lambda_bounds[1], size=L)
                rb = rng.uniform(beta_bounds[0], beta_bounds[1], size=B)
                starts.append(np.concatenate([rl, rb]))

        
        method = 'SLSQP'
        best_l, best_b, best_obj = None, None, -float('inf')
        objs = []
        for s in starts:
            try:
                if method == 'trust-constr':
                    res = minimize(
                        fun=negative_log_likelihood,
                        x0=s,
                        bounds=bounds,
                        method=method,
                        jac='3-point',
                        hess=SR1(),
                        options={'maxiter': 100000, 'gtol': 1e-3, 'xtol': 1e-3},
                    )
                else:
                    res = minimize(
                        fun=negative_log_likelihood,
                        x0=s,
                        bounds=bounds,
                        method=method,
                        options={'maxiter': 100000, 'ftol': 1e-4},
                    )
            except Exception:
                continue
            lam = np.clip(res.x[:L], lambda_bounds[0], lambda_bounds[1])
            bet = np.clip(res.x[L:], beta_bounds[0], beta_bounds[1])
            obj = self.calculate_objective(lam, bet)
            if np.isfinite(obj):
                objs.append(obj)
                if obj > best_obj:
                    best_obj, best_l, best_b = obj, lam, bet

        if best_l is None:
            best_l = np.full(L, 0.5 * (lambda_bounds[0] + lambda_bounds[1]))
            best_b = np.zeros(B)
            best_obj = self.calculate_objective(best_l, best_b)
            objs = [best_obj]

        worst_obj = float(np.min(objs))
        median_obj = float(np.median(objs))
        return best_l, best_b, best_obj, worst_obj, median_obj

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run NQR benchmarks.")
    parser.add_argument('-d', nargs='+', help="List of datasets: ModeCanada, SwissMetro, Heating, Car, Fishing")
    parser.add_argument('-p', nargs='+', help="List of percentages: 20, 50, 80")
    parser.add_argument('-i', nargs='+', help="List of instances: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10")
    args = parser.parse_args()
    configurations = itertools.product(args.d, args.p, args.i)

    for dataset, pct, idx in configurations:
        name = f"{dataset}_{pct}pct_{idx}"
        print("=" * 80)
        print(f"Solving {name}...")
        path = f"/data/{dataset}/{name}.dat"
        data = Data()
        data.read_data(path)
        bnb_solver = BnBSolver()
        bnb_solver.data = data
        bnb_solver.solve(name, dataset)
