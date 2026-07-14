import psutil


class NetworkCollector:


    def collect(self):

        net = psutil.net_io_counters()


        return {

            "bytes_sent":
                net.bytes_sent,

            "bytes_received":
                net.bytes_recv,

            "packets_sent":
                net.packets_sent,

            "packets_received":
                net.packets_recv,

            "errors_in":
                net.errin,

            "errors_out":
                net.errout,

            "drops_in":
                net.dropin,

            "drops_out":
                net.dropout
        }
