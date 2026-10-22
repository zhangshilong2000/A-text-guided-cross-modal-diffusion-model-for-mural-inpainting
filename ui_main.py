
import sys

from options.test_options import TestOptions
from gui.ui_model import ui_model
from PyQt5 import QtWidgets


def main():
    app = QtWidgets.QApplication(sys.argv)

    # Parse the same options used by test.py so that checkpoints, DDIM steps,
    # mask type, and device selection stay consistent between CLI and GUI.
    opt = TestOptions().parse()

    try:
        my_gui = ui_model(opt)
        my_gui.show()
    except Exception as exc:
        QtWidgets.QMessageBox.critical(
            None,
            "Initialization error",
            "Failed to start the mural inpainting GUI:\n%s" % exc,
        )
        raise
    finally:
        sys.exit(app.exec_())


if __name__ == "__main__":
    main()