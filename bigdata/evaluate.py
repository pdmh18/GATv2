"""Stage 5: threshold on validation, metrics on test, figures and report."""
import json

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

from . import config  # noqa: E402

LABELS = {'mllib_logistic_regression': 'Logistic Regression (Spark MLlib)', 'mllib_random_forest': 'Random Forest (Spark MLlib)',
          'sklearn_logistic_regression': 'Logistic Regression (scikit-learn)', 'sklearn_random_forest': 'Random Forest (scikit-learn)',
          'isolation_forest': 'Isolation Forest (scikit-learn)', 'mllib_gbt': 'Gradient Boosted Trees (Spark MLlib)',
          'sklearn_hist_gradient_boosting': 'Hist Gradient Boosting (scikit-learn)'}


def choose_threshold(y, s):
    """Maximum F1 on validation; ties go to the higher threshold."""
    p, r, t = precision_recall_curve(y, s)
    p, r = p[:-1], r[:-1]
    f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)
    best = len(f1) - 1 - int(np.argmax(f1[::-1]))
    return float(t[best])


def metrics(y, s, thr):
    pred = s >= thr
    tp, fp = int(np.sum(pred & (y == 1))), int(np.sum(pred & (y == 0)))
    fn, tn = int(np.sum(~pred & (y == 1))), int(np.sum(~pred & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'threshold': thr, 'precision': precision, 'recall': recall, 'f1': f1,
            'average_precision': float(average_precision_score(y, s)), 'roc_auc': float(roc_auc_score(y, s)),
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn}


def evaluate_all(scores):
    out = {}
    for name, df in scores.items():
        val, test = df[df.split == 'validation'], df[df.split == 'test']
        thr = choose_threshold(val.label.to_numpy(), val.score.to_numpy())
        out[name] = {'validation': metrics(val.label.to_numpy(), val.score.to_numpy(), thr),
                     'test': metrics(test.label.to_numpy(), test.score.to_numpy(), thr)}
    return out


def figures(cfg, scores, results, importance, details):
    fig_dir = config.local(cfg, 'figures')
    fig_dir.mkdir(parents=True, exist_ok=True)
    test = {n: d[d.split == 'test'] for n, d in scores.items()}
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for n, d in test.items():
        y, s = d.label.to_numpy(), d.score.to_numpy()
        p, r, _ = precision_recall_curve(y, s)
        ax[0].plot(r, p, label=f"{LABELS[n]} (AP={results[n]['test']['average_precision']:.3f})")
        fpr, tpr, _ = roc_curve(y, s)
        ax[1].plot(fpr, tpr, label=f"{LABELS[n]} (AUC={results[n]['test']['roc_auc']:.3f})")
    ax[1].plot([0, 1], [0, 1], 'k--', lw=1)
    ax[0].set(title='Đường Precision–Recall (test)', xlabel='Recall', ylabel='Precision', ylim=(0, 1.02))
    ax[1].set(title='Đường ROC (test)', xlabel='False positive rate', ylabel='True positive rate')
    for a in ax:
        a.grid(alpha=.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / 'pr_roc.png', dpi=150)
    plt.close(fig)

    best = max(results, key=lambda n: results[n]['validation']['f1'])
    m = results[best]['test']
    fig, a = plt.subplots(figsize=(4.6, 4.2))
    cm = np.array([[m['tn'], m['fp']], [m['fn'], m['tp']]])
    a.imshow(cm, cmap='Blues')
    for i in range(2):
        for j in range(2):
            a.text(j, i, f'{cm[i, j]:,}', ha='center', va='center', color='white' if cm[i, j] > cm.max() / 2 else 'black')
    a.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Bình thường', 'Bất thường'], yticklabels=['Bình thường', 'Bất thường'],
          xlabel='Dự đoán', ylabel='Thực tế', title=f'Ma trận nhầm lẫn: {LABELS[best]}')
    a.title.set_fontsize(8)
    fig.tight_layout()
    fig.savefig(fig_dir / 'confusion_best.png', dpi=150)
    plt.close(fig)

    if 'sklearn_random_forest' in importance:
        imp = sorted(importance['sklearn_random_forest'].items(), key=lambda kv: kv[1], reverse=True)[:15][::-1]
        fig, a = plt.subplots(figsize=(7, 5))
        a.barh([k for k, _ in imp], [v for _, v in imp], color='#2563eb')
        a.set(title='Độ quan trọng đặc trưng (Random Forest, train)', xlabel='Importance')
        fig.tight_layout()
        fig.savefig(fig_dir / 'rf_importance.png', dpi=150)
        plt.close(fig)

    if 'isolation_forest' in test:
        d = test['isolation_forest']
        fig, a = plt.subplots(figsize=(7, 4))
        bins = np.linspace(0, 1, 50)
        a.hist(d[d.label == 0].score, bins=bins, alpha=.6, label='Bình thường', color='#2563eb', density=True)
        a.hist(d[d.label == 1].score, bins=bins, alpha=.6, label='Bất thường', color='#ef4444', density=True)
        a.set(title='Điểm bất thường Isolation Forest (test)', xlabel='Điểm (0–1)', ylabel='Mật độ')
        a.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / 'isolation_forest_scores.png', dpi=150)
        plt.close(fig)

    top = details[details.transaction_id.isin(test[best].transaction_id)].merge(test[best][['transaction_id', 'score', 'label']], on='transaction_id')
    top = top.sort_values('score', ascending=False).head(20)
    top.to_csv(config.local(cfg, 'reports') / 'top_suspicious.csv', index=False)
    fig, a = plt.subplots(figsize=(11, 6))
    a.axis('off')
    rows = [[str(int(r.transaction_id)), str(int(r.step)), f'{r.amount:,.2f}', r.type, f'{r.score:.3f}', 'Có' if r.label else 'Không']
            for r in top.itertuples()]
    tab = a.table(cellText=rows, colLabels=['Giao dịch (dòng)', 'Step', 'Số tiền', 'Loại', 'Điểm', 'Thực sự gian lận'], loc='center')
    tab.auto_set_font_size(False)
    tab.set_fontsize(8)
    tab.scale(1, 1.3)
    a.set_title(f'20 giao dịch nghi vấn nhất trên tập test ({LABELS[best]})', fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / 'top_suspicious.png', dpi=150)
    plt.close(fig)
    return best, top


def report(cfg, results, seconds, best, meta, prep):
    ref = cfg.get('reference')
    pct = lambda v: f'{v * 100:.2f}%'
    t = prep['splits']
    balances = 'có' if cfg['features']['use_balances'] else 'không'
    lines = ['# Big Data baselines trên PaySim: kết quả trên tập test', '',
             f"Dữ liệu: PaySim, {sum(v['count'] for v in t.values()):,} giao dịch; chia theo step 70/15/15 "
             f"(train {t['train']['count']:,} / validation {t['validation']['count']:,} / test {t['test']['count']:,}; gian lận "
             f"{t['train']['anomaly']:,} / {t['validation']['anomaly']:,} / {t['test']['anomaly']:,}). "
             'Ngưỡng chọn trên validation (F1 cao nhất) rồi cố định.',
             f'Đặc trưng: {len(meta["feature_names"])}, dùng số dư trước giao dịch: {balances}. Chỉ dùng thông tin từ các step trước.', '',
             '| Mô hình | Precision | Recall | F1 | AP | ROC-AUC | Ngưỡng | Thời gian train (s) |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for n, r in sorted(results.items(), key=lambda kv: kv[1]['validation']['f1'], reverse=True):
        x = r['test']
        lines.append(f"| {LABELS[n]} | {pct(x['precision'])} | {pct(x['recall'])} | {pct(x['f1'])} | {x['average_precision']:.4f} | {x['roc_auc']:.4f} | {x['threshold']:.4f} | {seconds.get(n, '')} |")
    if ref:
        g = ref['test']
        lines.append(f"| {ref['name']} (tham chiếu) | {pct(g['precision'])} | {pct(g['recall'])} | {pct(g['f1'])} | {g['average_precision']:.4f} | {g['roc_auc']:.4f} | | |")
    lines += ['', f'Mô hình có F1 validation cao nhất: **{LABELS[best]}**.', '']
    if ref and cfg['features']['use_balances'] != ref.get('uses_balances', False):
        lines += ['Dòng tham chiếu không dùng số dư còn các mô hình ở đây có dùng, nên không so sánh trực tiếp được; xem lần chạy không dùng số dư.', '']
    lines += ['## Giới hạn', '- Dữ liệu mô phỏng, một seed, một lần chạy; chưa có khoảng tin cậy.',
              '- 99,85% tài khoản nguồn chỉ xuất hiện một lần nên lịch sử tài khoản chỉ dựng ở phía nhận.',
              '- Isolation Forest không dùng nhãn khi huấn luyện; nhãn chỉ dùng chọn ngưỡng và đánh giá.',
              '- Điểm từ trọng số lớp không phải xác suất đã hiệu chỉnh.']
    out = config.local(cfg, 'reports')
    (out / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf8')
    (out / 'report.json').write_text(json.dumps({'results': results, 'train_seconds': seconds, 'best_by_validation_f1': best,
                                                 'class_weight_positive': meta['class_weight_positive'], 'splits': prep['splits'],
                                                 'use_balances': cfg['features']['use_balances']}, indent=2), encoding='utf8')
