OptimizationParams = dict(
    deform_lr_init = 0.00016 * 5,
    deform_lr_final = 0.0000016,
    deform_lr_delay_mult = 0.01,
    deform_lr_max_steps = 40_000,

    multires = 6,
    t_multires = 6,
    layers = 4,
    densify_grad_threshold = 0.0007,
    iterations = 40_000
)