from omegaconf import OmegaConf

# stable_pretraining registers ${eval:} at import, and some tests do too.
# A second registration of the same name is the same resolver, so ignore it.
_register = OmegaConf.register_new_resolver


def _register_new_resolver(name, resolver, *, replace=False, use_cache=False):
    if not replace and OmegaConf.has_resolver(name):
        return
    return _register(name, resolver, replace=replace, use_cache=use_cache)


OmegaConf.register_new_resolver = _register_new_resolver
