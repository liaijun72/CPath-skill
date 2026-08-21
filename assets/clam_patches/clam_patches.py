# -*- coding: utf-8 -*-
"""Bundled CLAM patch definitions for CPath-skill.

Each TEXT_PATCHES entry is (relative path inside the CLAM repo, original
snippet, patched snippet) with an optional 4th element: a set of ``os.name``
values restricting the patch to specific platforms (e.g. ``{"nt"}`` for the
Windows-only DataLoader worker fixes; ``None`` = apply on all platforms).
patch_clam.py applies them idempotently:

- snippet already patched -> skipped
- original snippet found  -> replaced
- neither found           -> warning, file left untouched

COPY_FILES lists files that should exist in the repo (path under
assets/clam_patches/, path inside the CLAM repo).
"""

COPY_FILES = [
    ("training_metrics.py", "utils/training_metrics.py"),
]

TEXT_PATCHES = [
    # ---- Windows robustness: DataLoader workers (Windows-only) ----
    (
        "extract_features_fp.py",
        "{'num_workers': 8, 'pin_memory': True}",
        "{'num_workers': 0, 'pin_memory': True}",
        {"nt"},
    ),
    (
        "vis_utils/heatmap_utils.py",
        "get_simple_loader(roi_dataset, batch_size=batch_size, num_workers=8)",
        "get_simple_loader(roi_dataset, batch_size=batch_size, num_workers=0)",
        {"nt"},
    ),
    (
        "utils/utils.py",
        "kwargs = {'num_workers': 4, 'pin_memory': False, 'num_workers': num_workers} if device.type == \"cuda\" else {}",
        "kwargs = {'num_workers': 0, 'pin_memory': False} if device.type == \"cuda\" else {}",
        {"nt"},
    ),
    (
        "utils/utils.py",
        "kwargs = {'num_workers': 4} if device.type == \"cuda\" else {}",
        "kwargs = {'num_workers': 0} if device.type == \"cuda\" else {}",
        {"nt"},
    ),
    # ---- Windows robustness: score2percentile flattens 2D ref ----
    (
        "vis_utils/heatmap_utils.py",
        """def score2percentile(score, ref):
    percentile = percentileofscore(ref, score)
    return percentile""",
        """def score2percentile(score, ref):
    if ref.ndim > 1:
        ref = ref.flatten()
    percentile = percentileofscore(ref, score)
    return percentile""",
    ),
    # ---- main.py: import training_metrics ----
    (
        "main.py",
        """from utils.core_utils import train
from dataset_modules.dataset_generic import Generic_WSI_Classification_Dataset, Generic_MIL_Dataset""",
        """from utils.core_utils import train
from utils.training_metrics import plot_summary, save_history_json
from dataset_modules.dataset_generic import Generic_WSI_Classification_Dataset, Generic_MIL_Dataset""",
    ),
    # ---- main.py: fold loop collects extended metrics + histories ----
    (
        "main.py",
        """    all_test_auc = []
    all_val_auc = []
    all_test_acc = []
    all_val_acc = []
    folds = np.arange(start, end)
    for i in folds:
        seed_torch(args.seed)
        train_dataset, val_dataset, test_dataset = dataset.return_splits(from_id=False, 
                csv_path='{}/splits_{}.csv'.format(args.split_dir, i))
        
        datasets = (train_dataset, val_dataset, test_dataset)
        results, test_auc, val_auc, test_acc, val_acc  = train(datasets, i, args)
        all_test_auc.append(test_auc)
        all_val_auc.append(val_auc)
        all_test_acc.append(test_acc)
        all_val_acc.append(val_acc)
        #write results to pkl""",
        """    all_test_auc = []
    all_val_auc = []
    all_test_acc = []
    all_val_acc = []
    all_test_balanced_acc = []
    all_test_precision = []
    all_test_recall = []
    all_test_f1 = []
    histories = []
    folds = np.arange(start, end)
    for i in folds:
        seed_torch(args.seed)
        train_dataset, val_dataset, test_dataset = dataset.return_splits(from_id=False, 
                csv_path='{}/splits_{}.csv'.format(args.split_dir, i))
        
        datasets = (train_dataset, val_dataset, test_dataset)
        results, test_auc, val_auc, test_acc, val_acc, history = train(datasets, i, args)
        all_test_auc.append(test_auc)
        all_val_auc.append(val_auc)
        all_test_acc.append(test_acc)
        all_val_acc.append(val_acc)
        test_metrics = history.get('final_test_metrics', {})
        all_test_balanced_acc.append(test_metrics.get('balanced_accuracy', float('nan')))
        all_test_precision.append(test_metrics.get('precision_macro', float('nan')))
        all_test_recall.append(test_metrics.get('recall_macro', float('nan')))
        all_test_f1.append(test_metrics.get('f1_macro', float('nan')))
        histories.append(history)
        #write results to pkl""",
    ),
    # ---- main.py: summary.csv extended columns + summary plots ----
    (
        "main.py",
        """    final_df = pd.DataFrame({'folds': folds, 'test_auc': all_test_auc, 
        'val_auc': all_val_auc, 'test_acc': all_test_acc, 'val_acc' : all_val_acc})

    if len(folds) != args.k:
        save_name = 'summary_partial_{}_{}.csv'.format(start, end)
    else:
        save_name = 'summary.csv'
    final_df.to_csv(os.path.join(args.results_dir, save_name))""",
        """    final_df = pd.DataFrame({'folds': folds, 'test_auc': all_test_auc, 
        'val_auc': all_val_auc, 'test_acc': all_test_acc, 'val_acc' : all_val_acc,
        'test_balanced_acc': all_test_balanced_acc, 'test_precision': all_test_precision,
        'test_recall': all_test_recall, 'test_f1': all_test_f1})

    if len(folds) != args.k:
        save_name = 'summary_partial_{}_{}.csv'.format(start, end)
    else:
        save_name = 'summary.csv'
    final_df.to_csv(os.path.join(args.results_dir, save_name))

    if histories:
        plot_summary(histories, args.results_dir)
        save_history_json({'folds': [int(f) for f in folds], 'histories': histories},
                          os.path.join(args.results_dir, 'training_histories.json'))""",
    ),
    # ---- main.py: --lr_scheduler argument ----
    (
        "main.py",
        """parser.add_argument('--opt', type=str, choices = ['adam', 'sgd'], default='adam')
parser.add_argument('--drop_out', type=float, default=0.25, help='dropout')""",
        """parser.add_argument('--opt', type=str, choices = ['adam', 'sgd'], default='adam')
parser.add_argument('--lr_scheduler', type=str, choices = ['none', 'cosine', 'plateau'], default='none',
                    help='learning rate scheduler (default: none; cosine or plateau)')
parser.add_argument('--drop_out', type=float, default=0.25, help='dropout')""",
    ),
    # ---- main.py: settings include lr_scheduler ----
    (
        "main.py",
        """            'weighted_sample': args.weighted_sample,
            'opt': args.opt}""",
        """            'weighted_sample': args.weighted_sample,
            'opt': args.opt,
            'lr_scheduler': args.lr_scheduler}""",
    ),
    # ---- core_utils.py: import training_metrics ----
    (
        "utils/core_utils.py",
        """from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.metrics import auc as calc_auc""",
        """from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.metrics import auc as calc_auc
from utils.training_metrics import compute_metrics, plot_fold_history, save_history_json""",
    ),
    # ---- core_utils.py: optional LR scheduler after optimizer ----
    (
        "utils/core_utils.py",
        """    print('\\nInit optimizer ...', end=' ')
    optimizer = get_optim(model, args)
    print('Done!')""",
        """    print('\\nInit optimizer ...', end=' ')
    optimizer = get_optim(model, args)
    print('Done!')

    lr_scheduler = None
    if getattr(args, 'lr_scheduler', 'none') == 'cosine':
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.max_epochs)
        print('Init CosineAnnealingLR scheduler...')
    elif getattr(args, 'lr_scheduler', 'none') == 'plateau':
        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10)
        print('Init ReduceLROnPlateau scheduler...')""",
    ),
    # ---- core_utils.py: history dict + epoch loop ----
    (
        "utils/core_utils.py",
        """    if args.early_stopping:
        early_stopping = EarlyStopping(patience = 20, stop_epoch=50, verbose = True)

    else:
        early_stopping = None
    print('Done!')

    for epoch in range(args.max_epochs):
        if args.model_type in ['clam_sb', 'clam_mb'] and not args.no_inst_cluster:     
            train_loop_clam(epoch, model, train_loader, optimizer, args.n_classes, args.bag_weight, writer, loss_fn)
            stop = validate_clam(cur, epoch, model, val_loader, args.n_classes, 
                early_stopping, writer, loss_fn, args.results_dir)
        
        else:
            train_loop(epoch, model, train_loader, optimizer, args.n_classes, writer, loss_fn)
            stop = validate(cur, epoch, model, val_loader, args.n_classes, 
                early_stopping, writer, loss_fn, args.results_dir)
        
        if stop: 
            break""",
        """    if args.early_stopping:
        early_stopping = EarlyStopping(patience = 20, stop_epoch=50, verbose = True)

    else:
        early_stopping = None
    print('Done!')

    # per-epoch history for metrics/LR curves
    history = {
        'epochs': [],
        'lr': [],
        'train_loss': [],
        'train_error': [],
        'val_loss': [],
        'val_error': [],
        'val_auc': [],
        'val_balanced_accuracy': [],
        'val_precision_macro': [],
        'val_recall_macro': [],
        'val_f1_macro': [],
        'val_specificity_macro': [],
    }

    for epoch in range(args.max_epochs):
        history['epochs'].append(epoch)
        history['lr'].append(optimizer.param_groups[0]['lr'])

        if args.model_type in ['clam_sb', 'clam_mb'] and not args.no_inst_cluster:
            train_metrics = train_loop_clam(epoch, model, train_loader, optimizer, args.n_classes, args.bag_weight, writer, loss_fn)
            stop = validate_clam(cur, epoch, model, val_loader, args.n_classes, 
                early_stopping, writer, loss_fn, args.results_dir, history=history)
        
        else:
            train_metrics = train_loop(epoch, model, train_loader, optimizer, args.n_classes, writer, loss_fn)
            stop = validate(cur, epoch, model, val_loader, args.n_classes, 
                early_stopping, writer, loss_fn, args.results_dir, history=history)

        if train_metrics is not None:
            history['train_loss'].append(train_metrics['loss'])
            history['train_error'].append(train_metrics['error'])

        if lr_scheduler is not None:
            if isinstance(lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                lr_scheduler.step(history['val_loss'][-1])
            else:
                lr_scheduler.step()
        
        if stop: 
            break""",
    ),
    # ---- core_utils.py: final summary unpacks extended metrics ----
    (
        "utils/core_utils.py",
        """    _, val_error, val_auc, _= summary(model, val_loader, args.n_classes)
    print('Val error: {:.4f}, ROC AUC: {:.4f}'.format(val_error, val_auc))

    results_dict, test_error, test_auc, acc_logger = summary(model, test_loader, args.n_classes)
    print('Test error: {:.4f}, ROC AUC: {:.4f}'.format(test_error, test_auc))""",
        """    _, val_error, val_auc, _, val_metrics = summary(model, val_loader, args.n_classes)
    print('Val error: {:.4f}, ROC AUC: {:.4f}'.format(val_error, val_auc))

    results_dict, test_error, test_auc, acc_logger, test_metrics = summary(model, test_loader, args.n_classes)
    print('Test error: {:.4f}, ROC AUC: {:.4f}'.format(test_error, test_auc))
    print('Test metrics: acc {:.4f}, balanced_acc {:.4f}, precision {:.4f}, recall {:.4f}, f1 {:.4f}, specificity {:.4f}'.format(
        test_metrics['accuracy'], test_metrics['balanced_accuracy'], test_metrics['precision_macro'],
        test_metrics['recall_macro'], test_metrics['f1_macro'], test_metrics['specificity_macro']))""",
    ),
    # ---- core_utils.py: save fold history/curves + return history ----
    (
        "utils/core_utils.py",
        """    if writer:
        writer.add_scalar('final/val_error', val_error, 0)
        writer.add_scalar('final/val_auc', val_auc, 0)
        writer.add_scalar('final/test_error', test_error, 0)
        writer.add_scalar('final/test_auc', test_auc, 0)
        writer.close()
    return results_dict, test_auc, val_auc, 1-test_error, 1-val_error """,
        """    if writer:
        writer.add_scalar('final/val_error', val_error, 0)
        writer.add_scalar('final/val_auc', val_auc, 0)
        writer.add_scalar('final/test_error', test_error, 0)
        writer.add_scalar('final/test_auc', test_auc, 0)
        writer.close()

    history['final_val_metrics'] = val_metrics
    history['final_test_metrics'] = test_metrics
    save_history_json(history, os.path.join(writer_dir, 'training_history.json'))
    plot_fold_history(history, os.path.join(writer_dir, 'metrics_curves.png'))
    return results_dict, test_auc, val_auc, 1-test_error, 1-val_error, history""",
    ),
    # ---- core_utils.py: train_loop_clam returns metrics ----
    (
        "utils/core_utils.py",
        """    if writer:
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('train/error', train_error, epoch)
        writer.add_scalar('train/clustering_loss', train_inst_loss, epoch)

def train_loop(epoch, model, loader, optimizer, n_classes, writer = None, loss_fn = None):   """,
        """    if writer:
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('train/error', train_error, epoch)
        writer.add_scalar('train/clustering_loss', train_inst_loss, epoch)
    return {'loss': train_loss, 'error': train_error, 'acc': 1 - train_error}

def train_loop(epoch, model, loader, optimizer, n_classes, writer = None, loss_fn = None):   """,
    ),
    # ---- core_utils.py: train_loop returns metrics + validate signature ----
    (
        "utils/core_utils.py",
        """    if writer:
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('train/error', train_error, epoch)

   
def validate(cur, epoch, model, loader, n_classes, early_stopping = None, writer = None, loss_fn = None, results_dir=None):""",
        """    if writer:
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('train/error', train_error, epoch)
    return {'loss': train_loss, 'error': train_error, 'acc': 1 - train_error}

   
def validate(cur, epoch, model, loader, n_classes, early_stopping = None, writer = None, loss_fn = None, results_dir=None, history=None):""",
    ),
    # ---- core_utils.py: validate fills history ----
    (
        "utils/core_utils.py",
        """    if n_classes == 2:
        auc = roc_auc_score(labels, prob[:, 1])
    
    else:
        auc = roc_auc_score(labels, prob, multi_class='ovr')
    
    
    if writer:""",
        """    if n_classes == 2:
        auc = roc_auc_score(labels, prob[:, 1])
    
    else:
        auc = roc_auc_score(labels, prob, multi_class='ovr')

    if history is not None:
        metrics = compute_metrics(labels, prob, n_classes)
        history['val_loss'].append(val_loss)
        history['val_error'].append(val_error)
        history['val_auc'].append(auc)
        history['val_balanced_accuracy'].append(metrics['balanced_accuracy'])
        history['val_precision_macro'].append(metrics['precision_macro'])
        history['val_recall_macro'].append(metrics['recall_macro'])
        history['val_f1_macro'].append(metrics['f1_macro'])
        history['val_specificity_macro'].append(metrics['specificity_macro'])
    
    
    if writer:""",
    ),
    # ---- core_utils.py: validate_clam signature ----
    (
        "utils/core_utils.py",
        "def validate_clam(cur, epoch, model, loader, n_classes, early_stopping = None, writer = None, loss_fn = None, results_dir = None):",
        "def validate_clam(cur, epoch, model, loader, n_classes, early_stopping = None, writer = None, loss_fn = None, results_dir = None, history=None):",
    ),
    # ---- core_utils.py: validate_clam fills history ----
    (
        "utils/core_utils.py",
        """        auc = np.nanmean(np.array(aucs))

    print('\\nVal Set, val_loss: {:.4f}, val_error: {:.4f}, auc: {:.4f}'.format(val_loss, val_error, auc))""",
        """        auc = np.nanmean(np.array(aucs))

    if history is not None:
        metrics = compute_metrics(labels, prob, n_classes)
        history['val_loss'].append(val_loss)
        history['val_error'].append(val_error)
        history['val_auc'].append(auc)
        history['val_balanced_accuracy'].append(metrics['balanced_accuracy'])
        history['val_precision_macro'].append(metrics['precision_macro'])
        history['val_recall_macro'].append(metrics['recall_macro'])
        history['val_f1_macro'].append(metrics['f1_macro'])
        history['val_specificity_macro'].append(metrics['specificity_macro'])

    print('\\nVal Set, val_loss: {:.4f}, val_error: {:.4f}, auc: {:.4f}'.format(val_loss, val_error, auc))""",
    ),
    # ---- core_utils.py: summary returns extended metrics ----
    (
        "utils/core_utils.py",
        """    return patient_results, test_error, auc, acc_logger""",
        """    test_metrics = compute_metrics(all_labels, all_probs, n_classes)
    return patient_results, test_error, auc, acc_logger, test_metrics""",
    ),
]
