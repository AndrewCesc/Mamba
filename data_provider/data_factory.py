from data_provider.data_loader import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom, \
    Dataset_Pred
from torch.utils.data import DataLoader

data_dict = {
    'ETTh1': Dataset_ETT_hour,
    'ETTh2': Dataset_ETT_hour,
    'ETTm1': Dataset_ETT_minute,
    'ETTm2': Dataset_ETT_minute,
    'custom': Dataset_Custom,
}


def data_provider(args, flag):
    Data = data_dict[args.data]
    timeenc = 0 if args.embed != 'timeF' else 1

    if flag == 'test':
        shuffle_flag = False
        drop_last = True
        batch_size = 1  # bsz=1 for evaluation
        freq = args.freq
        stride = args.test_stride
    elif flag == 'pred':
        shuffle_flag = False
        drop_last = False
        batch_size = 1
        freq = args.freq
        stride = args.stride
        Data = Dataset_Pred
    elif flag == 'val':
        shuffle_flag = False
        drop_last = False
        batch_size = args.batch__val_size
        freq = args.freq
        stride = args.stride
    else:
        shuffle_flag = True
        drop_last = True
        freq = args.freq
        stride = args.stride


    if flag == 'pred':
        # Dataset_Pred has different parameters than other datasets
        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            timeenc=timeenc,
            freq=freq,
            scale=True,
            inverse=args.inverse
        )
    else:
        # For other datasets (train, test, val)
        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len, stride],
            features=args.features,
            target=args.target,
            timeenc=timeenc,
            freq=freq,
            offset=args.offset,
            num_train_steps=args.num_train_steps,
            num_val_steps=args.num_val_steps,
            num_test_steps=args.num_test_steps,
            norm=args.norm,
            data_split_strategy=args.data_split_strategy,
        )


    if flag == 'train':
        if args.full_batch=='True':
            batch_size = len(data_set)
        else:
            batch_size = args.batch_size

    print(flag, len(data_set))
    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=args.num_workers,
        drop_last=drop_last)
    return data_set, data_loader
