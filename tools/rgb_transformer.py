import sys
import os
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QVBoxLayout, QHBoxLayout, QWidget, QPushButton, QLineEdit, QComboBox
from PyQt5.QtWidgets import QApplication, QWidget, QWidgetItem, QGridLayout, QHBoxLayout, QLabel, QPushButton, QScrollArea, QToolBar, QAction, QToolButton, QFileDialog
from PyQt5.QtGui import QPixmap, QImage, QIcon
from PyQt5.QtCore import Qt, QTimer
import gevent
import numpy as np
from rgb_transform import TiffLoader


output_image = None
OUTPUT = "OUTPUT"
CONFIG_FILE = "config_gui.toml"



class MainWindow(QMainWindow):
    def __init__(self):        
        super().__init__()
        self.tiff_to_rgb_loader = TiffLoader(True, merge_spectral_images=True, spect_number=0, channel_dim=0, config_file=CONFIG_FILE)
        self.file_names = []
        self.num_columns = 4

        # Create the toolbar
        toolbar = QToolBar()
        self.addToolBar(toolbar)

        # Create toolbar actions
        #button1 = QToolButton()
        #action2 = QAction("Save RGB", self)

        # Create toolbar actions
        #button1 = QAction(QIcon("send@4x.png"), "Send", self)
        #button1.setObjectName("sendButton")

        #button1.setIcon(QIcon('send@4x.png'))
        #button1.setText("Send")
        #button1.clicked.connect(self.send_files)
        #button1.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)

        # Add actions to the toolbar
        #toolbar.addWidget(button1)
        

        button2 = QToolButton()
        button2.setIcon(QIcon("save@4x.png"))
        button2.setText("Save")
        button2.clicked.connect(self.save_images)
        button2.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)

        toolbar.addWidget(button2)
        

        combobox = QComboBox()
        combobox.addItem('Channels First')
        combobox.addItem('Channels Last')
        combobox.currentIndexChanged.connect(self.set_channel_dim)
        
        toolbar.addWidget(combobox)


        # Apply stylesheets to the toolbar button
        toolbar.setStyleSheet("""
            QToolButton {
                background-color: grey;
                border-radius: 5px;
            }
            QToolButton::menu-indicator {
                image: url('send@4x.png');
            }
        """)


        # Add actions to the toolbar
        #toolbar.addAction(action1)
        #toolbar.addAction(action2)

        # Create the central widget
        central_widget = QWidget()
        central_widget.setMinimumWidth(800)
        central_widget.setMinimumHeight(600)
        self.setCentralWidget(central_widget)



        # Create the main layout
        self.main_layout = QHBoxLayout(central_widget)

        # Create the scroll area
        scroll_area = QScrollArea()
        scroll_area.setFixedWidth(415)
        self.main_layout.addWidget(scroll_area)

        # Create the thumbnails layout
        self.thumbnails_widget = QWidget()
        self.thumbnails_widget.setFixedWidth(410)
        self.thumbnails_layout = QGridLayout(self.thumbnails_widget)
        scroll_area.setWidget(self.thumbnails_widget)
        scroll_area.setWidgetResizable(True)

        # Create the detail view label
        self.detailed_view_label = QLabel()
        self.main_layout.addWidget(self.detailed_view_label)


        self.setAcceptDrops(True)


    def save_images(self):
        file_dialog = QFileDialog()
        file_dialog.setFileMode(QFileDialog.Directory)


        if file_dialog.exec_():
            file_path = file_dialog.selectedFiles()[0]

            for idx, fn in enumerate(self.file_names):

                qlab = self.thumbnails_layout.itemAt(idx).widget()
                pixmap = qlab.pixmap()
                save_path = os.path.join(file_path,"_".join(os.path.basename(fn).split('.')[:-1])+'.png')
                if not pixmap.isNull():
                    pixmap.save(save_path,'PNG')
                print(f"save im to {save_path}")
        print("finished saving")


    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event):
        files = [url.toLocalFile() for url in event.mimeData().urls()]
        for file in files:
            self.file_names.append(file)
            self.add_thumbnail(file)
            
            
    def set_channel_dim(self, index):
        channel_dim = -1 if index==1 else 0
        self.tiff_to_rgb_loader = TiffLoader(True, merge_spectral_images=True, spect_number=0, channel_dim=channel_dim, config_file=CONFIG_FILE)

    def load_tiff(self, file: str) -> np.ndarray:
        im = self.tiff_to_rgb_loader(file)

        print(im.shape)
        return np.array(im)# tifffile.imread(file).astype(np.int32)

    @staticmethod
    def normalize_image_for_view(im: np.ndarray) ->np.ndarray:
        im = im-im.min()
        im = im/im.max()        
        return im

    def add_thumbnail(self, file):
        thumbnail_label = QLabel()

        im = self.normalize_image_for_view(self.load_tiff(file))
        pixmap = self.numpy_to_qpixmap(im)

        thumbnail_label.setPixmap(pixmap.scaledToWidth(100))

        self.thumbnails_layout.addWidget(thumbnail_label, (len(self.file_names)-1) // self.num_columns, (len(self.file_names)-1)  % self.num_columns)
        thumbnail_label.mousePressEvent = lambda event, f=file: self.show_detailed_view_from_file(f)

    def show_detailed_view_from_file(self, file):
        im = self.normalize_image_for_view(self.load_tiff(file))
        pixmap = self.numpy_to_qpixmap(im)
        pixmap = pixmap.scaledToWidth(500)
        self.detailed_view_label.setPixmap(pixmap)

    def show_detailed_view_from_pixmap(self, pixmap: QPixmap):
        pixmap = pixmap.scaledToWidth(500)
        self.detailed_view_label.setPixmap(pixmap)

    def send_files(self):
        images = []

        for file in self.file_names:
            images.append(self.send_thumbnail(file))

        for idx, (im,fn) in enumerate(zip(images, self.file_names)):
            qlab = self.thumbnails_layout.itemAt(idx).widget()
            qlab.setText(fn)
            qlab.setPixmap(im)
            qlab.mousePressEvent = lambda event, f=im: self.show_detailed_view_from_pixmap(f)



    def send_thumbnail(self, file):
        # Convert thumbnail to bytes array

        img_data = np.array(self.tiff_to_rgb_loader(file)).astype(np.uint8)

        # Send thumbnail to the server
        #try:
            
        shape = img_data.shape
        #infer_input = grpcclient.InferInput("INPUT", shape, "INT32")
        #infer_input.set_data_from_numpy(img_data)#, binary_data=True)

        #triton_client = grpcclient.InferenceServerClient(url="shafi.tu-ilmenau.de:3444", # http:31037  grpc:31038 # out 3444
         #                                                verbose=False,
         #                                               ssl=True,
         #                                               ssl_options={},
         #                                               insecure=True,
         #                                               ssl_context_factory=gevent.ssl._create_unverified_context)


        #outputs = grpcclient.InferRequestedOutput("OUTPUT")

        #response = triton_client.infer(model_name="rgb", inputs=[infer_input], outputs=[outputs])
        output_data = response.as_numpy(img_data)


        output_data = output_data - output_data.min()
        output_data = output_data/output_data.max()
        output_image = self.numpy_to_qpixmap(output_data)
        return output_image


            #self.detailed_view_label.setPixmap(output_image)


        #except Exception as e:
        #    print(e)
        #    print(f"Error sending thumbnail to server: {e}")



    @staticmethod
    def numpy_to_qpixmap(data):
        # Rescale the data to [0, 255]
        data = np.array(data * 255).astype(np.uint8)
        #data = data.reshape(224,224,3)
        data = data.swapaxes(0, -1).swapaxes(0, 1)
        # Create QImage from the data
        print(data.shape)
        height, width, _ = data.shape
        bytes_per_line = 3 * width
        image = QImage(data.flatten(), width, height, bytes_per_line, QImage.Format_RGB888)

        # Convert QImage to QPixmap
        pixmap = QPixmap.fromImage(image)

        return pixmap

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
