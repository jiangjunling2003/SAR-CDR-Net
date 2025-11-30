import importlib

MODULE_REGISTRY = {
    'MRFFI': 'models.modules.mrffi',
    'FasterNet': 'models.modules.fasternet',
    'SEAA': 'models.modules.seaa',
    'CDR': 'models.modules.cdr',
    # additional components
    'AgentFPN': 'models.modules.agentfpn',
    'MobileNetV3': 'models.modules.backbone_mobilenetv3',
    'YOLOHead': 'models.modules.yolo_head',
    'PCA': 'models.modules.pca',
}

def build_module(name, **kwargs):
    """Dynamically import a module implementation and return its `build` result.

    Each module file should expose a `build(cfg)` function that returns a nn.Module.
    """
    if name not in MODULE_REGISTRY:
        raise KeyError(f"Module {name} not registered")
    mod_path = MODULE_REGISTRY[name]
    mod = importlib.import_module(mod_path)
    if not hasattr(mod, 'build'):
        raise AttributeError(f"Module {mod_path} has no `build(cfg)` function")
    return mod.build(**kwargs)
