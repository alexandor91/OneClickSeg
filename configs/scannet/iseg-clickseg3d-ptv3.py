# Reference reproduction scaffold, NOT the original paper configuration.
backbone = dict(type='PT-v3m1', in_channels=6, shuffle_orders=False,
                order=('z','z-trans','hilbert','hilbert-trans'))
grid_size = 0.02
embedding_dim = 64
learning_rate = 0.0001
epochs = 20
seed = 42
