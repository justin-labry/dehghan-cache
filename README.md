# Dehghan's Caching Agent on RLlib


RLlib agent for Dehghan's networking caching algorithm


python analyze_npz.py results_dehghan_fifo_fig_5_mu.npz --full-output dehghan_fifo_all_data.txt
npz를 분석하여 ID,Hit Ratio, Utility, Requests,Hits 를 txt로 출력


python analyze_results.py result.pickle
analysis_output 폴더 및에 각종 분석 csv, json 및 png 파일 생성


source .venv/bin/activate && python experiments/experiment0/plots/plot_results2.py
모든 plots를 쭉 생성.


python analyze_npz.py results_numerical_lru_fig_5.npz --full-output results_numerical_lru_fig_5.txt

python analyze_npz.py results_lru_fig_5.npz --full-output results_lru_fig_5.txt