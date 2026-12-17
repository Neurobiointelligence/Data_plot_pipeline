"""전처리 산출물로 바로 그림을 만드는 패키지.

    import nbi_plots as npl
    sessions = npl.load_sessions([r'E:\\data\\10385_2026-10-02_15-33-58'])
    npl.list_plots()                                  # 그릴 수 있는 그림
    npl.plot('entry_heatmap', sessions)               # 기본 entry = general
    npl.plot('entry_heatmap', sessions, entry='genuine')
"""
from .frame_figures import pick_frame
from .miniscope_figures import load_miniscope
from .plots import list_plots, new_run_dir, options, plot, set_options
from .sessions import export_trials, load_sessions, threat_table, trial_table
