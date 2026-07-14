from abc import ABC, abstractmethod
from .models import TelemetryRecord


class CollectorPlugin(ABC):


    name = "base"


    @abstractmethod
    def collect(self) -> TelemetryRecord:

        pass
