import platform


def get_collector():


    system = platform.system()


    if system == "Darwin":

        from .macos import MacOSCollector

        return MacOSCollector()


    elif system == "Linux":

        from .linux import LinuxCollector

        return LinuxCollector()


    elif system == "Windows":

        from .windows import WindowsCollector

        return WindowsCollector()


    else:

        raise RuntimeError(
            f"Unsupported OS: {system}"
        )
