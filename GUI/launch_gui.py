"""Start the clean SLM application with real devices disconnected by default."""
import argparse
import os
import sys


def main(argv=None):
    """Run Qt, optionally enabling replay devices or a headless startup check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--simulate', action='store_true', help='Use explicitly simulated devices')
    parser.add_argument('--smoke-test', action='store_true', help='Start offscreen and close cleanly')
    args = parser.parse_args(argv)
    if args.smoke_test:
        os.environ['QT_QPA_PLATFORM'] = 'offscreen'

    from PyQt5.QtCore import QTimer
    from PyQt5.QtWidgets import QApplication
    from .experiment_workflow import ExperimentWorkflow
    from .main_window import MainWindow
    from .qt_task_runner import QtTaskRunner, SLMDisplayBridge

    app = QApplication([sys.argv[0]])
    app.setApplicationName('SLM Experiment')
    bridge = SLMDisplayBridge()
    runner = QtTaskRunner()
    window = MainWindow(ExperimentWorkflow(slm=bridge), runner, bridge, simulated=args.simulate)
    window.show()
    if args.smoke_test:
        QTimer.singleShot(250, window.close)
    return app.exec_()


if __name__ == '__main__':
    raise SystemExit(main())
