from mosek.fusion import *
import sys
import argparse
import itertools
import numpy as np
import time
from scipy.optimize import SR1, minimize
from scipy.special import logsumexp
import pandas as pd
import os

sys.setrecursionlimit(100000)

class Data:
    def __init__(self):
        self.nIndividuals = 0
        self.nAlternatives = 0
        self.nAttributes = 0
        self.attributes = []
        self.choice_sets = []
        self.choice_alternatives = []

    def read_data(self, path):
        file = open(path, 'r').readlines()
        self.nIndividuals = int(file[0])
        self.nAlternatives = int(file[1])
        self.nAttributes = int(file[2])
        nests = int(file[3]  )
        line = 4
        for _ in range(self.nIndividuals):
            self.attributes.append(list())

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

class ExpConeSolver:
    def __init__(self):
        self.output =''
        self.data = Data()
        self.time_limit = 0
        self.gap = 0
        self.time_for_solve = 0

    def solve(self, name, dataset):
        with Model('mnl_mosek') as M:
            t = M.variable('t', data.nIndividuals, Domain.unbounded())
            z = M.variable('z', [data.nIndividuals, data.nAlternatives], Domain.unbounded())
            beta = M.variable('beta', data.nAttributes, Domain.unbounded())

            # sum_{j in choice_sets of i} z_{ij} <= 1
            constraint_z = Expr.vstack(
                [
                    Expr.sum(Expr.vstack([z.index(i, j) for j in data.choice_sets[i]])) 
                        for i in range(data.nIndividuals)
                ]
            )
            M.constraint(constraint_z, Domain.lessThan(1.0))

            # (z_{ij}, 1, e^{beta * attributes{i} - t_i}) in exp_cone
            for i in range(data.nIndividuals):
                for j in data.choice_sets[i]:
                    beta_x_attr = Expr.dot(data.attributes[i][j], beta)
                    
                    M.constraint(
                        Expr.vstack(
                            z.index(i, j),
                            1.0,
                            Expr.sub(beta_x_attr, t.index(i))
                        ), 
                        Domain.inPExpCone()
                    )

            # Objective: max sum(beta * attributes - t)
            obj_terms = []
            for i in range(data.nIndividuals):
                chosen_j = data.choice_alternatives[i]
                beta_x_attr_chosen = Expr.dot(data.attributes[i][chosen_j], beta)
                obj_terms.append(Expr.sub(beta_x_attr_chosen, t.index(i)))
                
            M.objective(ObjectiveSense.Maximize, Expr.sum(Expr.vstack(obj_terms)))

            M.setSolverParam("mioTolRelGap", 1e-6)
            M.setSolverParam("mioTolAbsGap", 1e-6)
            M.setSolverParam("optimizerMaxTime", 3600.0)

            M.solve()
            M.acceptedSolutionStatus(AccSolutionStatus.Feasible)

            sol_beta = M.getVariable('beta').level()

            best_bound = M.dualObjValue()
            best_solution = M.primalObjValue()

            if best_solution != 0:
                gap = abs(best_solution - best_bound) / abs(best_solution) * 100
            else:
                gap = 0.0

            os.makedirs(f"/solution/LogitQR/Expcone/{dataset}", exist_ok=True)
            output = open(f"/solution/LogitQR/Expcone/{dataset}/{name}.txt", "w+")
            output.write("%.7f %.7f %.7f\n" % (best_solution, M.getSolverDoubleInfo("optimizerTime"), gap))
            for k in range(data.nAttributes):
                output.write("%.5f " % (sol_beta[k]))
            output.close()

            print("Objective: %.7f" % (best_solution))
            print("beta: ", sol_beta)
            print("Time: %.7f" % (M.getSolverDoubleInfo("optimizerTime")))

class ScipySolver:
    def __init__(self):
        self.output = ''
        self.num_iter = 0
        self.n_starts = 5

    def obj(self, beta, X, chosen, avail):
        V = np.dot(X, beta)

        n_individuals = X.shape[0]
        V_chosen = V[np.arange(n_individuals), chosen]
        V_masked = np.where(avail, V, -np.inf)

        log_denom = logsumexp(V_masked, axis=1)
        obj_value = -np.sum(V_chosen - log_denom)

        self.num_iter += 1
        return obj_value

    def solve(self, name, dataset, solver, seed=12345):
        X = np.array(data.attributes)
        chosen = np.array(data.choice_alternatives)

        avail = np.zeros((data.nIndividuals, data.nAlternatives), dtype=bool)
        for i in range(data.nIndividuals):
            for j in data.choice_sets[i]:
                avail[i, j] = True

        rng = np.random.default_rng(seed)
        starts = [np.zeros(data.nAttributes)]
        for _ in range(self.n_starts - 1):
            starts.append(rng.uniform(-100, 100, size=data.nAttributes))

        objectives, runtimes = [], []
        total_iter = 0
        best_obj, best_beta = -np.inf, None

        overall_start = time.time()
        for s, x0 in enumerate(starts):
            if time.time() - overall_start > 3600:
                print(f"  [time limit] stopping after {s} start(s)")
                break

            self.num_iter = 0
            run_start = time.time()
            if solver == 'trust-constr':
                result = minimize(
                    self.obj, x0,
                    args=(X, chosen, avail),
                    method=solver,
                    jac='3-point',
                    hess=SR1(),
                    options={'maxiter': 100000, 'gtol': 1e-3, 'xtol': 1e-3},
                )
            else:
                result = minimize(
                    self.obj, x0,
                    args=(X, chosen, avail),
                    method=solver,
                    options={'maxiter': 100000, 'ftol': 1e-6}
                )
            run_time = time.time() - run_start

            ll = -result.fun
            objectives.append(ll)
            runtimes.append(run_time)
            total_iter += self.num_iter

            print(f"  start {s + 1}/{self.n_starts} "
                  f"({'zeros' if s == 0 else 'random'}): "
                  f"obj = {ll:.7f}  time = {run_time:.4f}s  evals = {self.num_iter}")

            if ll > best_obj:
                best_obj, best_beta = ll, result.x

        best_objective = best_obj
        worst_objective = float(np.min(objectives))
        total_runtime = float(np.sum(runtimes))
        mean_runtime = float(np.mean(runtimes))

        os.makedirs(f"/solution/LogitQR/{solver}/{dataset}", exist_ok=True)
        output = open(f"/solution/LogitQR/{solver}/{dataset}/{name}.txt", "w+")
        output.write("%.7f %.7f %.7f %.7f %d %d\n" % (
            best_objective, worst_objective, total_runtime, mean_runtime,
            len(objectives), total_iter))
        for k in range(data.nAttributes):
            output.write("%.5f " % (best_beta[k]))
        output.close()

        print(f"  --> best obj = {best_objective:.7f} | worst obj = {worst_objective:.7f} "
              f"| total time = {total_runtime:.4f}s | mean time = {mean_runtime:.4f}s "
              f"({len(objectives)} runs)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Logit-QR benchmarks.")
    parser.add_argument('-d', nargs='+', help="List of datasets: ModeCanada, SwissMetro, Heating,...")
    parser.add_argument('-p', nargs='+', help="List of percentages: 20, 50, 80")
    parser.add_argument('-i', nargs='+', help="List of instances: 1, 2, 3,..., 10")
    args = parser.parse_args()
    configuaration = itertools.product(args.d, args.p, args.i)

    for dataset, pct, idx in configuaration:
        name = f"{dataset}_{pct}pct_{idx}"
        print("="*80)
        print(f"Running dataset: {name}")
        path = f"/data/{dataset}/{name}.dat"
        data = Data()
        data.read_data(path)
        print(f"SCIPY SOLVER:")
        scipy_solver = ScipySolver()
        scipy_solver.solve(name, dataset, solver='SLSQP')
        print(f"\nEXPCONE SOLVER:")
        expcone_solver = ExpConeSolver()
        expcone_solver.solve(name, dataset)
