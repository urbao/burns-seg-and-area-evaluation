from abc import ABC, abstractmethod


class ReconstructionStrategy(ABC):
    @abstractmethod
    def run(self, pipeline):
        pass
