from hhm.collector.platform.macos import MacOSCollector


collector = MacOSCollector()


data = collector.collect()


print(
    data.to_dict()
)
