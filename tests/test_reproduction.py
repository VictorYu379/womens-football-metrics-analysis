import sys
import re
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from study_paths import DATA, EVIDENCE
from reproduce import match_losses, make_weights, load_test, tables
from equivalent_budget import fitted_curve, predict, crossing
from player_assets import order_case_matches, select_case_players

class ReproductionTests(unittest.TestCase):
    def test_loss_sums_keep_action_weighting(self):
        truth=np.array([[1,0],[0,1],[1,1]],dtype=float)
        probability=np.array([[.9,.1],[.2,.8],[.7,.6]])
        grouped=match_losses(probability,truth,np.array([0,0,1]))
        direct=-(truth*np.log(probability)+(1-truth)*np.log1p(-probability))
        np.testing.assert_allclose(grouped.sum(0),direct.sum(0))

    def test_shared_draws_have_complete_match_counts(self):
        weights=make_weights(np.arange(231),17,20261127)
        np.testing.assert_array_equal(weights.sum(1),np.full(17,231))
        np.testing.assert_array_equal(weights,make_weights(np.arange(231),17,20261127))

    def test_censoring_and_known_curve(self):
        budgets=np.array([50,100,200,300,400,500,540])
        losses=.03+.005*(budgets/100)**(-.8)
        fitted=fitted_curve(budgets,losses)
        self.assertAlmostEqual(crossing(fitted,float(predict(fitted,400))),400,places=5)
        self.assertTrue(np.isposinf(crossing(fitted,0)))
        self.assertTrue(np.isneginf(crossing(fitted,1)))

    def test_fixed_test_split(self):
        actions,games,groups,counts=load_test()
        self.assertEqual(len(games),231)
        self.assertEqual(counts.sum(),669582)

    def test_common_run_correction(self):
        gains=pd.read_csv(EVIDENCE/'gain_decomposition.csv')
        np.testing.assert_allclose(gains.query('budget==50').beta_vs_source_pct,[.1234069,.2371009],atol=1e-6)
        self.assertTrue(gains.query('budget<540').paired_runs.eq(3).all())

    def test_case_matches_follow_dates_not_identifiers(self):
        matches=pd.DataFrame({'player_name':['Example']*3,'component':['vaep']*3,
                              'game_id':[100,200,300],'per90_difference':[.1,-.2,.3]})
        metadata=pd.DataFrame({'match_id':[100,200,300],
                               'match_date':['2024-03-01','2024-01-01','2024-02-01']})
        ordered=order_case_matches(matches,metadata)
        self.assertEqual(ordered.game_id.tolist(),[200,300,100])
        self.assertTrue(ordered.match_date.is_monotonic_increasing)
        np.testing.assert_allclose(ordered.per90_difference,[-.2,.3,.1])

    def test_case_matches_require_complete_dates(self):
        matches=pd.DataFrame({'player_name':['Example'],'component':['vaep'],'game_id':[100]})
        metadata=pd.DataFrame({'match_id':[200],'match_date':['2024-01-01']})
        with self.assertRaisesRegex(ValueError,'Every case match'):
            order_case_matches(matches,metadata)

    def test_cases_follow_the_same_selection_rule_after_w_retraining(self):
        players=pd.DataFrame({"player_id":[1,2,3,4],"player_name":["First","Second","Forward","Short record"],
            "position_bucket":["Center Back","Center Back","Forward","Center Back"],
            "test_games_played":[5,6,8,2],"test_minutes":[450,540,720,180],
            "C_adapter_per90":[.5,.1,5.,9.],"D_per90":[0.,.4,0.,0.]})
        self.assertEqual(select_case_players(players).player_id.tolist(),[1,2])

    def test_full_budget_women_source_intervals_use_current_losses(self):
        intervals=pd.read_csv(EVIDENCE/'predictive_intervals.csv')
        metrics=pd.read_csv(EVIDENCE/'metrics_used.csv')
        direct=metrics.query('method == "direct"').set_index(['source','target'])
        selected=intervals.query('group == "women_minus_source"')
        self.assertEqual(set(selected.target),{'scores','concedes'})
        self.assertEqual(len(selected),2)
        for record in selected.itertuples():
            expected=direct.loc[('D',record.target),'log_loss']-direct.loc[('C',record.target),'log_loss']
            self.assertAlmostEqual(record.difference,expected,places=12)
            self.assertLess(record.lower,record.difference)
            self.assertGreater(record.upper,record.difference)
            self.assertEqual(record.training_runs,1)

    def test_full_budget_table_order_and_small_source_values(self):
        with patch("player_assets.save_rows") as save_rows:
            tables()
        rows=next(call.args[1] for call in save_rows.call_args_list if call.args[0]=="full_budget")
        self.assertEqual([row[0] for row in rows],[
            "Constant-rate","M-1.59M","W-1.59M","M-4.58M",
            "M-4.58M + Intercept","M-4.58M + Logistic","M-4.58M + Action-context",
            "M-4.58M + Continued training","M-4.58M + Beta"])
        metrics=pd.read_csv(EVIDENCE/"metrics_used.csv")
        direct=metrics.query('source == "A" and method == "direct"').set_index("target")
        self.assertEqual(rows[1][1:],[f"{direct.loc[target,'log_loss']*1000:.3f}" for target in ("scores","concedes")])
        self.assertTrue(all(len(row)==3 for row in rows))
        for column in (1,2):
            values=[float(re.search(r'[0-9]+\.[0-9]+',row[column]).group()) for row in rows]
            highlighted=[index for index,row in enumerate(rows) if row[column].startswith(r"\textbf{")]
            self.assertTrue(highlighted)
            self.assertTrue(all(values[index]==min(values) for index in highlighted))

    def test_loss_interval_table_names_complete_models(self):
        with patch("player_assets.save_rows") as save_rows:
            tables()
        rows=next(call.args[1] for call in save_rows.call_args_list if call.args[0]=="loss_intervals")
        self.assertEqual([row[0] for row in rows],[
            "M-4.58M","W-1.59M","M-4.58M + Continued training","M-4.58M + Intercept"])

    def test_every_action_type_is_replaced_once(self):
        replacement=pd.read_csv(EVIDENCE/'action_replacement.csv')
        self.assertEqual(len(replacement),22)
        self.assertEqual(replacement.type.nunique(),22)
        self.assertTrue(replacement.rho_change.is_monotonic_decreasing)
        np.testing.assert_allclose(replacement.rho_change,replacement.replacement_rho-replacement.baseline_rho,atol=1e-12)

if __name__=='__main__':
    unittest.main()
