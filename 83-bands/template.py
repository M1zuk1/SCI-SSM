

def set_template(args):
    if args.template.find('sci_ssm') >= 0:
        args.learning_rate = 4e-4
        args.input_setting = 'H'
        args.input_mask = 'Mask'
        args.scheduler = 'CosineAnnealingLR'
        args.max_epoch = 500
