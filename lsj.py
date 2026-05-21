import pyqtgraph as pg
from utils import *
from PyQt5.QtGui import *
import PyQt5.QtWidgets as QtWidgets
import PyQt5.QtWidgets as QtWidgets
from PyQt5.QtCore import pyqtSignal, QTimer, QObject, QThread
import numpy as np
import time
import math
import sys
import os
import pylablib as pll
from pylablib.devices.Andor import AndorSDK2 as andor

from pylablib.devices.Andor.base import AndorError
from pylablib.devices.Andor import atmcd32d_lib
from pylablib.devices.Andor.atmcd32d_lib import wlib as lib
from pylablib.core.devio import interface
from pylablib.devices.utils import load_lib
from pylablib.devices.Andor import atmcd32d_defs as atmcd32d_defs


class TriggerMode(QtWidgets.QWidget):
    def __init__(self, ccd_cam: andor.AndorSDK2Camera):
        super().__init__()
        width = 100
        height = 30
        self.ccd_cam = ccd_cam

        self.trigger_mode_label = QtWidgets.QLabel("Trigger Mode")
        self.trigger_mode_label.setFixedHeight(height)
        self.trigger_mode_label.setFixedWidth(width)
        self.trigger_mode_label.setStyleSheet('''qproperty-alignment:AlignCenter; font-size:12pt;''')
        self.trigger_mode = QtWidgets.QComboBox()
        self.trigger_mode.addItems(["External", "Internal"])
        self.trigger_mode.setStyleSheet('''qproperty-alignment:AlignCenter; font-size:12pt;''')
        self.trigger_mode.setCurrentText("External")
        self.trigger_mode.setFixedHeight(height)
        self.trigger_mode.setFixedWidth(width)
        self.trigger_mode.currentIndexChanged.connect(self.change_triggermode)
        self.button_catchmode = QtWidgets.QPushButton("Kinetic", self)
        self.button_catchmode.setStyleSheet('''qproperty-alignment:AlignCenter; font-size:18pt;''')
        self.button_catchmode.setCheckable(True)  # 允许保持按下状态
        self.button_catchmode.setFixedHeight(height)
        self.button_catchmode.setFixedWidth(width)

        # 初始状态：红色、Kinetic
        self.button_catchmode.setStyleSheet("background-color: red; color: white; font-size: 18px;")

        # 信号连接
        self.button_catchmode.toggled.connect(self.change_triggermode)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.trigger_mode_label)
        layout.addWidget(self.trigger_mode)
        layout.addWidget(self.button_catchmode)

        self.timer = QTimer(self)
        self.timer.setInterval(200)
        self.timer.timeout.connect(self.Get_Image)

    # def change_timer(self, run):
    #     if run:
    #         self.timer.start()
    #     else:
    #         self.timer.stop()

    def change_triggermode(self, checked):
        """按钮状态切换时调用"""
        self.trigger_mode.blockSignals(True)  # 阻止信号触发
        self.button_catchmode.blockSignals(True)  # 阻止信号触发
        if checked:
            # 状态1：按下时显示绿色 Run
            self.button_catchmode.setText("Run")
            self.button_catchmode.setStyleSheet("background-color: green; color: white; font-size: 18px;")
            self.trigger_mode.setCurrentText("Internal")
            self.ccd_cam.set_trigger_mode('int')
            self.timer.start()
        else:
            # 状态2：弹起时显示红色 Kinetic
            self.button_catchmode.setText("Kinetic")
            self.button_catchmode.setStyleSheet("background-color: red; color: white; font-size: 18px;")
            self.trigger_mode.setCurrentText("External")
            self.ccd_cam.set_trigger_mode('ext')
            self.timer.stop()

        self.trigger_mode.blockSignals(False)  # 恢复信号触发
        self.button_catchmode.blockSignals(False)  # 恢复信号触发

    def Get_Image(self, timeout=10):
        self.ccd_cam.start_acquisition()
        start_time = time.time()
        while time.time() - start_time < timeout:
            time.sleep(0.05)
            # print(ccd_cam.get_status())
            # print(atmcd32d_defs.DRV_STATUS.DRV_ACQUIRING)
            if ccd_cam.get_status() == "acquiring":
                result = np.array(ccd_cam._read_frames([0, 1])[0])
                ccd_cam.stop_acquisition()
                print("success!")
                print(result.shape, result)
                return (result)

        # ccd_widget.state_bar.showMessage("Error: Acquisition timeout")
        self.ccd_cam.stop_acquisition()
        print("get image timeout")
        return []  # empty list for bad acquisition


class HVRange(QtWidgets.QWidget):
    def __init__(self, ccd_cam):
        super().__init__()
        self.ccd_cam = ccd_cam
        self.hv_par = [0, 0, 0, 0, 0, 0]
        width = 80
        self.H_start = LVNumCtrl(label='H start', func=self.Change_H_Start)
        self.H_start.setDecimals(0)
        # 以下之前用qtwidget自带的控件定义的
        # self.H_start = QtWidgets.QLabel("H start")
        # self.H_start_set = QtWidgets.QSpinBox()
        self.H_start.setRange(1, 512)   # 设置范围
        self.H_start.setValue(1)           # 默认值
        self.H_start.setFixedWidth(width)

        self.H_end = LVNumCtrl(label='H end', func=self.Change_H_End)
        self.H_end.setDecimals(0)
        self.H_end.setRange(1, 512)   # 设置范围
        self.H_end.setValue(512)           # 默认值
        self.H_end.setFixedWidth(width)

        self.V_start = LVNumCtrl(label='V start', func=self.Change_V_Start)
        self.V_start.setDecimals(0)
        self.V_start.setRange(1, 512)   # 设置范围
        self.V_start.setValue(241)           # 默认值
        self.V_start.setFixedWidth(width)

        self.V_end = LVNumCtrl(label='V end', func=self.Change_V_End)
        self.V_end.setDecimals(0)
        self.V_end.setRange(1, 512)   # 设置范围
        self.V_end.setValue(270)           # 默认值
        self.V_end.setFixedWidth(width)

        self.H_bin = LVNumCtrl(label='H bin', func=self.Change_H_Bin)
        self.H_bin.setDecimals(0)
        self.H_bin.setRange(1, 100)   # 设置范围
        self.H_bin.setValue(1)           # 默认值
        self.H_bin.setFixedWidth(width)

        self.V_bin = LVNumCtrl(label='V bin', func=self.Change_V_Bin)
        self.V_bin.setDecimals(0)
        self.V_bin.setRange(1, 100)   # 设置范围
        self.V_bin.setValue(1)           # 默认值
        self.V_bin.setFixedWidth(width)

        layout_start = QtWidgets.QVBoxLayout()
        layout_start.addWidget(self.H_start)
        layout_start.addWidget(self.V_start)

        layout_end = QtWidgets.QVBoxLayout()
        layout_end.addWidget(self.H_end)
        layout_end.addWidget(self.V_end)

        layout_bin = QtWidgets.QVBoxLayout()
        layout_bin.addWidget(self.H_bin)
        layout_bin.addWidget(self.V_bin)

        HV_layout = QtWidgets.QHBoxLayout(self)
        HV_layout.addLayout(layout_start)
        HV_layout.addLayout(layout_end)
        HV_layout.addLayout(layout_bin)

        # 需要用画图程序，将读取的数据画出来并根据参数调整缩放
        self.hv_par = [self.H_start.value(), self.H_end.value(), self.V_start.value(), self.V_end.value(), self.H_bin.value(), self.V_bin.value()]
        self.ccd_cam.setup_image_mode(*self.hv_par)

    def Change_H_Start(self, value):
        self.hv_par[0] = int(value)
        self.ccd_cam.setup_image_mode(*self.hv_par)

    def Change_H_End(self, value):
        self.hv_par[1] = int(value)
        self.ccd_cam.setup_image_mode(*self.hv_par)

    def Change_V_Start(self, value):
        self.hv_par[2] = int(value)
        self.ccd_cam.setup_image_mode(*self.hv_par)

    def Change_V_End(self, value):
        self.hv_par[3] = int(value)
        self.ccd_cam.setup_image_mode(*self.hv_par)

    def Change_H_Bin(self, value):
        self.hv_par[4] = int(value)
        self.ccd_cam.setup_image_mode(*self.hv_par)

    def Change_V_Bin(self, value):
        self.hv_par[5] = int(value)
        self.ccd_cam.setup_image_mode(*self.hv_par)


class EM_gain_and_expo_time(QtWidgets.QWidget):
    def __init__(self, ccd_cam):
        super().__init__()
        width = 100

        self.ccd_cam = ccd_cam
        self.EM_gain = LVNumCtrl(label='EM gain', func=self.change_EMgain, horizontal=True)
        self.EM_gain.label.setFixedWidth(width)
        self.EM_gain.setRange(1, 1000)   # 设置范围
        self.EM_gain.setValue(1)           # 默认值

        self.expo_time_k = LVNumCtrl(label="Expo time k", func=self.change_expotime, horizontal=True)
        self.expo_time_k.setDecimals(3)
        self.expo_time_k.label.setFixedWidth(width)
        self.expo_time_k.setValue(0.005)           # 默认值

        self.expo_time_s = LVNumCtrl(label="Expo time s", func=self.change_expotime, horizontal=True)
        self.expo_time_k.setDecimals(3)
        self.expo_time_s.label.setFixedWidth(width)
        self.expo_time_k.setValue(0.01)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.EM_gain)
        layout.addWidget(self.expo_time_k)
        layout.addWidget(self.expo_time_s)

    def change_EMgain(self, value):

        self.ccd_cam.set_EMCCD_gain(value)

    def change_expotime(self, value):

        self.ccd_cam.set_exposure(value)

    # TODO: 区分expo time k和s


class time_set_widget(QtWidgets.QWidget):
    def __init__(self, ccd_cam):
        super().__init__()

        self.ccd_cam = ccd_cam

        self.cycle_time = LVNumCtrl(label='Cycle Time')
        self.cycle_time.setValue(self.ccd_cam.get_cycle_timings()[2])
        self.cycle_time.setReadOnly(True)
        self.cycle_time.spin.lineEdit().setStyleSheet("background-color:lightgray;")

        self.clean_time = LVNumCtrl('Clean Time')
        self.clean_time.setValue(self.ccd_cam.get_keepclean_time())
        self.clean_time.setReadOnly(True)
        self.clean_time.spin.lineEdit().setStyleSheet("background-color:lightgray;")

        self.readout_time = LVNumCtrl('Readout Time')
        self.readout_time.setValue(self.ccd_cam.get_readout_time())
        self.readout_time.setReadOnly(True)
        self.readout_time.spin.lineEdit().setStyleSheet("background-color:lightgray;")

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.cycle_time)
        layout.addWidget(self.clean_time)
        layout.addWidget(self.readout_time)


class main_widget(QtWidgets.QWidget):
    def __init__(self, ccd_cam):
        super().__init__()
        self.setWindowTitle("CCD ixon程序")
        self.ccd_cam = ccd_cam
        self.state_bar = QtWidgets.QStatusBar(self)

        self.ui_gain = EM_gain_and_expo_time(self.ccd_cam)
        self.ui_hv_range = HVRange(self.ccd_cam)
        self.trigger_mode_widget = TriggerMode(self.ccd_cam)
        self.time_set_widget = time_set_widget(self.ccd_cam)
        layout = QtWidgets.QHBoxLayout(self)
        layout.addWidget(self.ui_gain)
        layout.addWidget(self.ui_hv_range)
        layout.addWidget(self.trigger_mode_widget)
        layout.addWidget(self.time_set_widget)


if __name__ == "__main__":
    num_cameras = andor.get_cameras_number()
    print(f"找到 {num_cameras} 台Andor相机")
    ccd_cam = andor.AndorSDK2Camera(temperature=-85, fan_mode='full')
    app = QtWidgets.QApplication(sys.argv)
    ccd_widget = main_widget(ccd_cam)
    ccd_widget.show()
    sys.exit(app.exec_())
# 获取连接的相机数量
# try:
#     # def __init__(self, idx=0, ini_path="", temperature=None, fan_mode="off", amp_mode=None)
#     num_cameras = andor.get_cameras_number()
#     print(f"找到 {num_cameras} 台Andor相机")
# # ccd_cam = andor.AndorSDK2Camera(temperature=-85, fan_mode='full')
# except AndorError as e:
#     print(f"{e}")

# print(ccd_cam._get_connection_parameters())
# print(ccd_cam.get_device_info())
# print(ccd_cam.get_capabilities())
# print(ccd_cam.get_amp_mode())