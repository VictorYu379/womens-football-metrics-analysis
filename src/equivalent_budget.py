import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar, nnls
from study_paths import DATA, EVIDENCE, SCRATCH, TARGETS, BUDGETS, COMMON_SEEDS, save_frame, write_json
from reproduce import make_weights

def fitted_curve(budgets, losses):
    budgets = np.asarray(budgets, dtype=float)
    scaled = np.asarray(losses, dtype=float)*1000
    def coefficients(exponent):
        design = np.column_stack([np.ones(len(budgets)), (budgets/100)**(-exponent)])
        weights, residual = nnls(design, scaled)
        return weights, residual
    solution = minimize_scalar(lambda exponent: coefficients(exponent)[1]**2, bounds=(.05,5), method="bounded", options={"xatol":1e-8})
    weights, residual = coefficients(solution.x)
    return dict(intercept=weights[0]/1000, amplitude=weights[1]/1000, exponent=solution.x, success=bool(solution.success))

def predict(curve, budgets):
    return curve["intercept"]+curve["amplitude"]*(np.asarray(budgets)/100)**(-curve["exponent"])

def crossing(curve, reference):
    if not curve["success"]:
        return np.nan
    if reference > predict(curve, 50):
        return -np.inf
    if reference < predict(curve, 540):
        return np.inf
    if reference <= curve["intercept"] or curve["amplitude"] <= 0:
        return np.inf
    return float(100*(curve["amplitude"]/(reference-curve["intercept"]))**(1/curve["exponent"]))

def credible_fit(budgets, observed, curve):
    residuals = observed-predict(curve,budgets)
    spread = np.ptp(observed)
    signs = np.where(np.abs(residuals)<.01*spread,0,np.sign(residuals))
    longest = current = 0
    previous = 0
    for sign in signs:
        current = current+1 if sign and sign == previous else int(sign != 0)
        longest=max(longest,current)
        previous=sign
    omitted=[]
    for index,budget in enumerate(budgets):
        keep=np.arange(len(budgets))!=index
        leave_out=fitted_curve(budgets[keep],observed[keep])
        omitted.append(abs(float(predict(leave_out,budget))-observed[index]))
    relative_error=float(np.mean(omitted)/spread)
    boundary=curve["exponent"]<.051 or curve["exponent"]>4.999
    credible=curve["success"] and not boundary and relative_error<=.10 and longest<5
    return dict(credible=bool(credible),loocv_mae_fraction=relative_error,longest_residual_sign_run=int(longest),exponent_at_boundary=bool(boundary)), residuals

def main():
    started=time.monotonic()
    directory=SCRATCH / "equivalent_budget"
    directory.mkdir(parents=True,exist_ok=True)
    cached=np.load(EVIDENCE / "predictive_match_losses.npz")
    with np.load(EVIDENCE / "women_match_losses.npz") as generated_losses:
        women=dict(generated_losses)
    women["b540_s42"]=cached["endpoint_D"]
    budgets=np.array(BUDGETS)
    counts=cached["action_counts"]
    weights=make_weights(cached["games"],2000,20261129)
    denominators=weights@counts
    records=[]
    draws_records=[]
    residual_records=[]
    figure,axes=plt.subplots(2,2,figsize=(9,6),layout="constrained")
    for column,target in enumerate(TARGETS):
        match_totals=np.stack([np.mean([women[f"b{budget}_s{seed}"][:,column] for seed in ((42,) if budget==540 else COMMON_SEEDS)],axis=0) for budget in budgets],axis=1)
        observed=match_totals.sum(0)/counts.sum()
        curve=fitted_curve(budgets,observed)
        diagnostics,residuals=credible_fit(budgets,observed,curve)
        grid=np.linspace(50,540,250)
        axes[0,column].plot(budgets,observed*1000,"o",label="Observed mean")
        axes[0,column].plot(grid,predict(curve,grid)*1000,label="Constrained fit")
        axes[0,column].set(title=target,ylabel="Test loss x 1000")
        axes[0,column].legend()
        axes[1,column].axhline(0,color="grey")
        axes[1,column].plot(budgets,residuals*1000,"o-")
        axes[1,column].set(xlabel="Women's training matches",ylabel="Observed minus fitted (x 1000)")
        for budget,residual in zip(budgets,residuals):
            residual_records.append(dict(target=target,budget=budget,residual=residual))
        sampled=weights@match_totals/denominators[:,None]
        fitted_samples=[]
        for draw,losses in enumerate(sampled):
            if time.monotonic()-started>7200:
                raise TimeoutError("Predeclared two-hour equivalent-budget limit reached")
            fitted_samples.append(fitted_curve(budgets,losses))
        for source in ("A","B","C"):
            source_losses=cached[f"endpoint_{source}"][:,column]
            source_draws=weights@source_losses/denominators
            point=crossing(curve,source_losses.sum()/counts.sum())
            crossings=np.array([crossing(fit,reference) for fit,reference in zip(fitted_samples,source_draws)])
            failures=int(np.isnan(crossings).sum())
            lower,upper=(np.nan,np.nan) if failures else np.quantile(crossings,[.025,.975],method="inverted_cdf")
            sensitivity=[]
            for seed in COMMON_SEEDS:
                seed_observed=np.array([women[f"b{budget}_s{42 if budget==540 else seed}"][:,column].sum()/counts.sum() for budget in budgets])
                sensitivity.append(crossing(fitted_curve(budgets,seed_observed),source_losses.sum()/counts.sum()))
            sensitivity_stable=np.isfinite(sensitivity).all() and np.ptp(sensitivity)<100
            in_range=float(np.isfinite(crossings).mean())
            stable=not failures and in_range>=.9 and np.isfinite([lower,upper]).all() and upper-lower<100 and sensitivity_stable
            placement="main_supporting" if diagnostics["credible"] and stable else "exploratory_appendix" if diagnostics["credible"] else "do_not_report_counts"
            records.append(dict(source=source,target=target,point=point,lower=lower,upper=upper,in_range_share=in_range,
                below_50_share=float(np.isneginf(crossings).mean()),above_540_share=float(np.isposinf(crossings).mean()),fit_failures=failures,
                seed17=sensitivity[0],seed29=sensitivity[1],seed43=sensitivity[2],placement=placement,**curve,**diagnostics))
            for draw,value in enumerate(crossings):
                draws_records.append(dict(source=source,target=target,draw=draw,crossing=value))
    figure.savefig(directory / "fit_diagnostics.png",dpi=160)
    plt.close(figure)
    result=pd.DataFrame(records)
    result.to_csv(directory / "equivalent_budget_diagnostics.csv",index=False)
    pd.DataFrame(draws_records).to_csv(directory / "crossings_all_draws.csv",index=False)
    pd.DataFrame(residual_records).to_csv(directory / "residuals.csv",index=False)
    write_json(directory / "decision.json",dict(seconds=time.monotonic()-started,plan="docs/ANALYSIS_PLAN.md",eligible_main=result.query('placement == "main_supporting"')[["source","target"]].to_dict("records"),requires_visual_residual_review=True))
    print(result.to_string(index=False),flush=True)
    return result

if __name__ == "__main__":
    main()
