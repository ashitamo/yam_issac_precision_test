"""Explicit numerical runtime profiles; reference data/config is never rewritten."""
PROFILES={
    'reference_gpu192':dict(device='cuda:0',solver_iterations=192),
    'fast_cpu16':dict(device='cpu',solver_iterations=16),
    'fast_cpu32':dict(device='cpu',solver_iterations=32),
}
def resolve_runtime(name,device,iterations=None):
    if name is None:return device,iterations
    profile=PROFILES[name]
    if iterations is not None and iterations!=profile['solver_iterations']:
        raise ValueError('Explicit solver iterations conflict with selected runtime profile')
    selected_device=device if name=='reference_gpu192' and str(device).startswith('cuda:') else profile['device']
    return selected_device,profile['solver_iterations']
