from typing import Dict, Type

class EncoderRegistry:
    def __init__(self):
        self._registry: Dict[str, Type] = {}
    
    def register(self, name: str = None):
        def wrapper(cls):
            key = name or cls.__name__
            self._registry[key] = cls
            return cls
        return wrapper
    
    def get_class(self, name: str):
        if name not in self._registry:
            raise KeyError(f"Encoder '{name}' not found in registry. "
                          f"Available encoders: {list(self._registry.keys())}")
        return self._registry[name]
    
    def list_encoders(self):
        return list(self._registry.keys())

encoder_registry = EncoderRegistry()