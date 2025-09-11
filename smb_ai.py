
import retro
from PyQt5 import QtGui, QtWidgets
from PyQt5.QtGui import QPainter, QBrush, QPen, QPolygonF, QColor, QImage, QPixmap
from PyQt5.QtCore import Qt, QPointF, QTimer, QRect
from PyQt5.QtWidgets import QVBoxLayout, QHBoxLayout, QLabel
from PIL import Image
from PIL import ImageQt
from typing import Tuple, List, Optional
import random
import sys
import math
import numpy as np
import argparse
import os
import time
# import cv2

from utils import SMB, EnemyType, StaticTileType, ColorMap, DynamicTileType
from config import Config
from nn_viz import NeuralNetworkViz
from mario import Mario, save_mario, save_stats, get_num_trainable_parameters, get_num_inputs, load_mario

from genetic_algorithm.individual import Individual
from genetic_algorithm.population import Population
from genetic_algorithm.selection import elitism_selection, tournament_selection, roulette_wheel_selection
from genetic_algorithm.crossover import simulated_binary_crossover as SBX
from genetic_algorithm.mutation import gaussian_mutation


normal_font = QtGui.QFont('Times', 11, QtGui.QFont.Normal)
font_bold = QtGui.QFont('Times', 11, QtGui.QFont.Bold)




def draw_border(painter: QPainter, size: Tuple[float, float]) -> None:
    painter.setPen(QPen(Qt.black, 1, Qt.SolidLine))
    painter.setBrush(QBrush(Qt.green, Qt.NoBrush))
    painter.setRenderHint(QPainter.Antialiasing)
    points = [(0, 0), (size[0], 0), (size[0], size[1]), (0, size[1])]
    qpoints = [QPointF(point[0], point[1]) for point in points]
    polygon = QPolygonF(qpoints)
    painter.drawPolygon(polygon)


class Visualizer(QtWidgets.QWidget):
    def __init__(self, parent, size, config: Config, nn_viz: NeuralNetworkViz):
        super().__init__(parent)
        self.size = size
        self.config = config
        self.nn_viz = nn_viz
        self.ram = None
        self.x_offset = 150
        self.tile_width, self.tile_height = self.config.Graphics.tile_size
        self.tiles = None
        self.enemies = None
        self._should_update = True

    def _draw_region_of_interest(self, painter: QPainter) -> None:
        # Grab mario row/col in our tiles
        mario = SMB.get_mario_location_on_screen(self.ram)
        mario_row, mario_col = SMB.get_mario_row_col(self.ram)
        x = mario_col
       
        color = QColor(255, 0, 217)
        painter.setPen(QPen(color, 3.0, Qt.SolidLine))
        painter.setBrush(QBrush(Qt.NoBrush))
        # draw a rectangle around the region of interest. height and width  is defined in the config file
        start_row, viz_width, viz_height = self.config.NeuralNetwork.input_dims
        painter.drawRect(x*self.tile_width + 5 + self.x_offset, start_row*self.tile_height + 5, viz_width*self.tile_width, viz_height*self.tile_height)


    def draw_tiles(self, painter: QPainter):
        if not self.tiles:
            return
        for row in range(15):
            for col in range(16):
                painter.setPen(QPen(Qt.black,  1, Qt.SolidLine))
                painter.setBrush(QBrush(Qt.white, Qt.SolidPattern))
                x_start = 5 + (self.tile_width * col) + self.x_offset
                y_start = 5 + (self.tile_height * row)

                loc = (row, col)
                tile = self.tiles[loc]

                if isinstance(tile, (StaticTileType, DynamicTileType, EnemyType)):
                    rgb = ColorMap[tile.name].value
                    
                    color = QColor(*rgb)
                    painter.setBrush(QBrush(color))
                else:
                    pass

                painter.drawRect(x_start, y_start, self.tile_width, self.tile_height)

    def paintEvent(self, event):
        painter = QPainter()
        painter.begin(self)

        if self._should_update:
            draw_border(painter, self.size)
            if not self.ram is None:
                self.draw_tiles(painter)
                self._draw_region_of_interest(painter)
                self.nn_viz.show_network(painter)
        else:
            # draw_border(painter, self.size)
            painter.setPen(QColor(0, 0, 0))
            painter.setFont(QtGui.QFont('Times', 30, QtGui.QFont.Normal))
            txt = 'Display is hidden.\nHit Ctrl+V to show\nConfig: {}'.format(args.config)
            painter.drawText(event.rect(), Qt.AlignCenter, txt)
            pass

        painter.end()

    def _update(self):
        self.update()


class GameWindow(QtWidgets.QWidget):
    def __init__(self, parent, size, config: Config):
        super().__init__(parent)
        self._should_update = True
        self.size = size
        self.config = config
        self.screen = None
        self.img_label = QtWidgets.QLabel(self)
        self.layout = QtWidgets.QVBoxLayout()
        self.layout.addWidget(self.img_label)
        self.setLayout(self.layout)
        

    def paintEvent(self, event):
        painter = QPainter()
        painter.begin(self)
        if self._should_update:
            draw_border(painter, self.size)
            if not self.screen is None:
                # self.img_label = QtWidgets.QLabel(self.centralWidget)
                # screen = self.env.reset()
    
                width = self.screen.shape[0] * 3 
                height = int(self.screen.shape[1] * 2)
                resized = self.screen
                original = QImage(self.screen, self.screen.shape[1], self.screen.shape[0], QImage.Format_RGB888)
                # Create the image and label
                qimage = QImage(original)
                # Center where the image will go
                x = (self.screen.shape[0] - width) // 2
                y = (self.screen.shape[1] - height) // 2
                self.img_label.setGeometry(0, 0, width, height)
                # Add image
                pixmap = QPixmap(qimage)
                pixmap = pixmap.scaled(width, height, Qt.KeepAspectRatio)
                self.img_label.setPixmap(pixmap)
        else:
            self.img_label.clear()
            # draw_border(painter, self.size)
        painter.end()

    def _update(self):
        self.update()

class InformationWidget(QtWidgets.QWidget):
    def __init__(self, parent, size, config):
        super().__init__(parent)
        self.size = size
        self.config = config

        self.grid = QtWidgets.QGridLayout()
        self.grid.setContentsMargins(0, 0, 0, 0)
        self._init_window()
        # self.grid.setSpacing(20)
        self.setLayout(self.grid)


    def _init_window(self) -> None:
        info_vbox = QVBoxLayout()
        info_vbox.setContentsMargins(0, 0, 0, 0)
        ga_vbox = QVBoxLayout()
        ga_vbox.setContentsMargins(0, 0, 0, 0)
        
        # Current Generation
        generation_label = QLabel()
        generation_label.setFont(font_bold)
        generation_label.setText('Generation:')
        generation_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.generation = QLabel()
        self.generation.setFont(normal_font)
        self.generation.setText("<font color='red'>" + '1' + '</font>')
        self.generation.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        hbox_generation = QHBoxLayout()
        hbox_generation.setContentsMargins(5, 0, 0, 0)
        hbox_generation.addWidget(generation_label, 1)
        hbox_generation.addWidget(self.generation, 1)
        info_vbox.addLayout(hbox_generation)

        # Current individual
        current_individual_label = QLabel()
        current_individual_label.setFont(font_bold)
        current_individual_label.setText('Individual:')
        current_individual_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.current_individual = QLabel()
        self.current_individual.setFont(normal_font)
        self.current_individual.setText('1/{}'.format(self.config.Selection.num_parents))
        self.current_individual.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        hbox_current_individual = QHBoxLayout()
        hbox_current_individual.setContentsMargins(5, 0, 0, 0)
        hbox_current_individual.addWidget(current_individual_label, 1)
        hbox_current_individual.addWidget(self.current_individual, 1)
        info_vbox.addLayout(hbox_current_individual)

        # Best fitness
        best_fitness_label = QLabel()
        best_fitness_label.setFont(font_bold)
        best_fitness_label.setText('Best Fitness:')
        best_fitness_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.best_fitness = QLabel()
        self.best_fitness.setFont(normal_font)
        self.best_fitness.setText('0')
        self.best_fitness.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        hbox_best_fitness = QHBoxLayout()
        hbox_best_fitness.setContentsMargins(5, 0, 0, 0)
        hbox_best_fitness.addWidget(best_fitness_label, 1)
        hbox_best_fitness.addWidget(self.best_fitness, 1)
        info_vbox.addLayout(hbox_best_fitness) 

        # Max Distance
        max_distance_label = QLabel()
        max_distance_label.setFont(font_bold)
        max_distance_label.setText('Max Distance:')
        max_distance_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.max_distance = QLabel()
        self.max_distance.setFont(normal_font)
        self.max_distance.setText('0')
        self.max_distance.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        hbox_max_distance = QHBoxLayout()
        hbox_max_distance.setContentsMargins(5, 0, 0, 0)
        hbox_max_distance.addWidget(max_distance_label, 1)
        hbox_max_distance.addWidget(self.max_distance, 1)
        info_vbox.addLayout(hbox_max_distance)

        # Generation Time
        gen_time_label = QLabel()
        gen_time_label.setFont(font_bold)
        gen_time_label.setText('Gen Time:')
        gen_time_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.generation_time = QLabel()
        self.generation_time.setFont(normal_font)
        self.generation_time.setText('0.00s')
        self.generation_time.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        hbox_gen_time = QHBoxLayout()
        hbox_gen_time.setContentsMargins(5, 0, 0, 0)
        hbox_gen_time.addWidget(gen_time_label, 1)
        hbox_gen_time.addWidget(self.generation_time, 1)
        info_vbox.addLayout(hbox_gen_time)

        # Num inputs
        num_inputs_label = QLabel()
        num_inputs_label.setFont(font_bold)
        num_inputs_label.setText('Num Inputs:')
        num_inputs_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        num_inputs = QLabel()
        num_inputs.setFont(normal_font)
        num_inputs.setText(str(get_num_inputs(self.config)))
        num_inputs.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        hbox_num_inputs = QHBoxLayout()
        hbox_num_inputs.setContentsMargins(5, 0, 0, 0)
        hbox_num_inputs.addWidget(num_inputs_label, 1)
        hbox_num_inputs.addWidget(num_inputs, 1)
        info_vbox.addLayout(hbox_num_inputs)

        # Trainable params
        trainable_params_label = QLabel()
        trainable_params_label.setFont(font_bold)
        trainable_params_label.setText('Trainable Params:')
        trainable_params_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        trainable_params = QLabel()
        trainable_params.setFont(normal_font)
        trainable_params.setText(str(get_num_trainable_parameters(self.config)))
        trainable_params.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        hbox_trainable_params = QHBoxLayout()
        hbox_trainable_params.setContentsMargins(5, 0, 0, 0)
        hbox_trainable_params.addWidget(trainable_params_label, 1)
        hbox_trainable_params.addWidget(trainable_params, 1)
        info_vbox.addLayout(hbox_trainable_params)

        # Selection
        selection_type = self.config.Selection.selection_type
        num_parents = self.config.Selection.num_parents
        num_offspring = self.config.Selection.num_offspring
        if selection_type == 'comma':
            selection_txt = '{}, {}'.format(num_parents, num_offspring)
        elif selection_type == 'plus':
            selection_txt = '{} + {}'.format(num_parents, num_offspring)
        else:
            raise Exception('Unkown Selection type "{}"'.format(selection_type))
        selection_hbox = self._create_hbox('Offspring:', font_bold, selection_txt, normal_font)
        ga_vbox.addLayout(selection_hbox)

        # Lifespan
        lifespan = self.config.Selection.lifespan
        lifespan_txt = 'Infinite' if lifespan == np.inf else str(lifespan)
        lifespan_hbox = self._create_hbox('Lifespan:', font_bold, lifespan_txt, normal_font)
        ga_vbox.addLayout(lifespan_hbox)

        # Mutation rate
        mutation_rate = self.config.Mutation.mutation_rate
        mutation_type = self.config.Mutation.mutation_rate_type.capitalize()
        mutation_txt = '{} {}% '.format(mutation_type, str(round(mutation_rate*100, 2)))
        mutation_hbox = self._create_hbox('Mutation:', font_bold, mutation_txt, normal_font)
        ga_vbox.addLayout(mutation_hbox)

        # Crossover
        crossover_selection = self.config.Crossover.crossover_selection
        if crossover_selection == 'roulette':
            crossover_txt = 'Roulette'
        elif crossover_selection == 'tournament':
            crossover_txt = 'Tournament({})'.format(self.config.Crossover.tournament_size)
        else:
            raise Exception('Unknown crossover selection "{}"'.format(crossover_selection))
        crossover_hbox = self._create_hbox('Crossover:', font_bold, crossover_txt, normal_font)
        ga_vbox.addLayout(crossover_hbox)

        # SBX eta
        sbx_eta_txt = str(self.config.Crossover.sbx_eta)
        sbx_hbox = self._create_hbox('SBX Eta:', font_bold, sbx_eta_txt, normal_font)
        ga_vbox.addLayout(sbx_hbox)

        # Layers
        num_inputs = get_num_inputs(self.config)
        hidden = self.config.NeuralNetwork.hidden_layer_architecture
        num_outputs = 6
        L = [num_inputs] + hidden + [num_outputs]
        layers_txt = '[' + ', '.join(str(nodes) for nodes in L) + ']'
        layers_hbox = self._create_hbox('Layers:', font_bold, layers_txt, normal_font)
        ga_vbox.addLayout(layers_hbox)

        self.grid.addLayout(info_vbox, 0, 0)
        self.grid.addLayout(ga_vbox, 0, 1)

    def _create_hbox(self, title: str, title_font: QtGui.QFont,
                     content: str, content_font: QtGui.QFont) -> QHBoxLayout:
        title_label = QLabel()
        title_label.setFont(title_font)
        title_label.setText(title)
        title_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        
        content_label = QLabel()
        content_label.setFont(content_font)
        content_label.setText(content)
        content_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        hbox = QHBoxLayout()
        hbox.setContentsMargins(5, 0, 0, 0)
        hbox.addWidget(title_label, 1)
        hbox.addWidget(content_label, 1)
        return hbox


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, config: Optional[Config] = None):
        super().__init__()
        global args
        self.config = config
        self.top = 150
        self.left = 150
        self.width = 1100
        self.height = 700

        # TODO: time addition
        self._gen_start_time = time.perf_counter()



        # TODO: adding stagnation penalty
        # ? here we are adding penalty if the max fitness has not improved in "stagnation threshold" generaions
        self.stagnation_threshold = 10
        self.stagnation_flag = False
        self.fitness_history = []
        self.stagnation_counter = 0

        self.title = 'Super Mario Bros AI'
        self.current_generation = 0
        # This is the generation that is actual 0. If you load individuals then you might end up starting at gen 12, in which case
        # gen 12 would be the true 0
        self._true_zero_gen = 0

        self._should_display = True
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update)
        # Keys correspond with B, NULL, SELECT, START, U, D, L, R, A
        # index                0  1     2       3      4  5  6  7  8
        self.keys = np.array( [0, 0,    0,      0,     0, 0, 0, 0, 0], np.int8)

        # I only allow U, D, L, R, A, B and those are the indices in which the output will be generated
        # We need a mapping from the output to the keys above
        self.ouput_to_keys_map = {
            0: 4,  # U
            1: 5,  # D
            2: 6,  # L
            3: 7,  # R
            4: 8,  # A
            5: 0   # B
        }

        # Initialize the starting population
        individuals: List[Individual] = []

        # Load any individuals listed in the args.load_inds
        num_loaded = 0
        if args.load_inds:
            # Overwrite the config file IF one is not specified
            if not self.config:
                try:
                    self.config = Config(os.path.join(args.load_file, 'settings.config'))
                except:
                    raise Exception(f'settings.config not found under {args.load_file}')

            set_of_inds = set(args.load_inds)

            for ind_name in os.listdir(args.load_file):
                if ind_name.startswith('best_ind_gen'):
                    ind_number = int(ind_name[len('best_ind_gen'):])
                    if ind_number in set_of_inds:
                        individual = load_mario(args.load_file, ind_name, self.config)
                        # Set debug stuff if needed
                        if args.debug:
                            individual.name = f'm{num_loaded}_loaded'
                            individual.debug = True
                        individuals.append(individual)
                        num_loaded += 1
            
            # Set the generation
            self.current_generation = max(set_of_inds) + 1  # +1 becauase it's the next generation
            self._true_zero_gen = self.current_generation

        # Load any individuals listed in args.replay_inds
        if args.replay_inds:
            # Overwrite the config file IF one is not specified
            if not self.config:
                try:
                    self.config = Config(os.path.join(args.replay_file, 'settings.config'))
                except:
                    raise Exception(f'settings.config not found under {args.replay_file}')

            for ind_gen in args.replay_inds:
                ind_name = f'best_ind_gen{ind_gen}'
                fname = os.path.join(args.replay_file, ind_name)
                if os.path.exists(fname):
                    individual = load_mario(args.replay_file, ind_name, self.config)
                    # Set debug stuff if needed
                    if args.debug:
                        individual.name= f'm_gen{ind_gen}_replay'
                        individual.debug = True
                    individuals.append(individual)
                else:
                    raise Exception(f'No individual named {ind_name} under {args.replay_file}')
        # If it's not a replay then we need to continue creating individuals
        else:
            num_parents = max(self.config.Selection.num_parents - num_loaded, 0)
            for _ in range(num_parents):
                individual = Mario(self.config)
                # Set debug stuff if needed
                if args.debug:
                    individual.name = f'm{num_loaded}'
                    individual.debug = True
                individuals.append(individual)
                num_loaded += 1

        self.best_fitness = 0.0
        self._current_individual = 0
        self.population = Population(individuals)

        
        
         

        self.mario = self.population.individuals[self._current_individual]
        
        self.max_distance = 0  # Track farthest traveled in level
        self.max_fitness = 0.0
        self.env = retro.make(game='SuperMarioBros-Nes', state=f'Level{self.config.Misc.level}')

        # Determine the size of the next generation based off selection type
        self._next_gen_size = None
        if self.config.Selection.selection_type == 'plus':
            self._next_gen_size = self.config.Selection.num_parents + self.config.Selection.num_offspring
        elif self.config.Selection.selection_type == 'comma':
            self._next_gen_size = self.config.Selection.num_offspring

        # If we aren't displaying we need to reset the environment to begin with
        if args.no_display:
            self.env.reset()
        else:
            self.init_window()

            # Set the generation in the label if needed
            if args.load_inds:
                txt = "<font color='red'>" + str(self.current_generation + 1) + '</font>'  # +1 because we switch from 0 to 1 index
                self.info_window.generation.setText(txt)

            # if this is a replay then just set current_individual to be 'replay' and set generation
            if args.replay_file:
                self.info_window.current_individual.setText('Replay')
                txt = f"<font color='red'>{args.replay_inds[self._current_individual] + 1}</font>"
                self.info_window.generation.setText(txt)

            self.show()

        if args.no_display:
            self._timer.start(1000 // 1000)
        else:
            self._timer.start(1000 // 60)

    def init_window(self) -> None:
        self.centralWidget = QtWidgets.QWidget(self)
        self.setCentralWidget(self.centralWidget)
        self.setWindowTitle(self.title)
        self.setGeometry(self.top, self.left, self.width, self.height)

        self.game_window = GameWindow(self.centralWidget, (514, 480), self.config)
        self.game_window.setGeometry(QRect(1100-514, 0, 514, 480))
        self.game_window.setObjectName('game_window')
        # # Reset environment and pass the screen to the GameWindow
        screen = self.env.reset()
        self.game_window.screen = screen
 
        self.viz = NeuralNetworkViz(self.centralWidget, self.mario, (1100-514, 700), self.config)

        self.viz_window = Visualizer(self.centralWidget, (1100-514, 700), self.config, self.viz)
        self.viz_window.setGeometry(0, 0, 1100-514, 700)
        self.viz_window.setObjectName('viz_window')
        self.viz_window.ram = self.env.get_ram()
        
        self.info_window = InformationWidget(self.centralWidget, (514, 700-480), self.config)
        self.info_window.setGeometry(QRect(1100-514, 480, 514, 700-480))

    def keyPressEvent(self, event):
        k = event.key()
        # m = {
        #     Qt.Key_Right : 7,
        #     Qt.Key_C : 8,
        #     Qt.Key_X: 0,
        #     Qt.Key_Left: 6,
        #     Qt.Key_Down: 5
        # }
        # if k in m:
        #     self.keys[m[k]] = 1
        # if k == Qt.Key_D:
        #     tiles = SMB.get_tiles(self.env.get_ram(), False)
        modifier = int(event.modifiers())
        if modifier == Qt.CTRL:
            if k == Qt.Key_V:
                self._should_display = not self._should_display

    def keyReleaseEvent(self, event):
        k = event.key()
        m = {
            Qt.Key_Right : 7,
            Qt.Key_C : 8,
            Qt.Key_X: 0,
            Qt.Key_Left: 6,
            Qt.Key_Down: 5
        }
        if k in m:
            self.keys[m[k]] = 0
    

    
    def _update(self) -> None:
        ret = self.env.step(self.mario.buttons_to_press)

        if not args.no_display:
            if self._should_display:
                self.game_window.screen = ret[0]
                self.game_window._should_update = True
                self.info_window.show()
                self.viz_window.ram = self.env.get_ram()
                self.viz_window.tiles = SMB.get_tiles(self.viz_window.ram)
                self.viz_window.enemies = SMB.get_enemy_locations(self.viz_window.ram)
                self.viz_window._should_update = True
            else:
                self.game_window._should_update = False
                self.info_window.hide()
                self.viz_window._should_update = False
            self.game_window._update()
            self.viz_window._update()

        ram = self.env.get_ram()
        tiles = SMB.get_tiles(ram)
        enemies = SMB.get_enemy_locations(ram)

        self.mario.update(ram, tiles, self.keys, self.ouput_to_keys_map)

        if self.mario.is_alive:
            if self.mario.farthest_x > self.max_distance:
                if args.debug:
                    print('New farthest distance:', self.mario.farthest_x)
                self.max_distance = self.mario.farthest_x
                if not args.no_display:
                    self.info_window.max_distance.setText(str(self.max_distance))
        else:
            self.mario.calculate_fitness()
            fitness = self.mario.fitness
            
            if fitness > self.max_fitness:
                self.max_fitness = fitness
                max_fitness = '{:.2f}'.format(self.max_fitness)
                if not args.no_display:
                    self.info_window.best_fitness.setText(max_fitness)
            
            # Next individual
            self._current_individual += 1

            if args.replay_file:
                if not args.no_display:
                    if self._current_individual >= len(args.replay_inds):
                        if args.debug:
                            print(f'Finished replaying {len(args.replay_inds)} best individuals')
                        sys.exit()
                    txt = f"<font color='red'>{args.replay_inds[self._current_individual] + 1}</font>"
                    self.info_window.generation.setText(txt)
            else:
                if (self.current_generation > self._true_zero_gen and self._current_individual == self._next_gen_size) or \
                    (self.current_generation == self._true_zero_gen and self._current_individual == self.config.Selection.num_parents):
                    self.next_generation()
                else:
                    if self.current_generation == self._true_zero_gen:
                        current_pop = self.config.Selection.num_parents
                    else:
                        current_pop = self._next_gen_size
                    if not args.no_display:
                        self.info_window.current_individual.setText('{}/{}'.format(self._current_individual + 1, current_pop))
            
            if args.no_display:
                self.env.reset()
            else:
                self.game_window.screen = self.env.reset()
            
            self.mario = self.population.individuals[self._current_individual]
            # Reset action counts for new individual
            self.mario.action_counts = {i: 0 for i in range(6)}
            self.mario.total_actions = 0

            if not args.no_display:
                self.viz.mario = self.mario




    def next_generation(self) -> None:
        end_time = time.perf_counter()
        elapsed_time = end_time - self._gen_start_time
        if not args.no_display:
            self.info_window.generation_time.setText(f'{elapsed_time:.2f}s')

        self._gen_start_time = time.perf_counter()
        self._increment_generation()
        self._current_individual = 0

        if not args.no_display:
            self.info_window.current_individual.setText('{}/{}'.format(self._current_individual + 1, self._next_gen_size))

        if args.debug:
            print("---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------")
            print(f'----Current Gen: {self.current_generation}, True Zero: {self._true_zero_gen}')
            print(f'Generation completed in {elapsed_time:.2f} seconds.')
            fittest = self.population.fittest_individual
            print(f'Best fitness of gen: {fittest.fitness}, Max dist of gen: {fittest.farthest_x}')
            num_wins = sum(individual.did_win for individual in self.population.individuals)
            pop_size = len(self.population.individuals)
            print(f'Wins: {num_wins}/{pop_size} (~{(float(num_wins)/pop_size*100):.2f}%)')
            print("Stagnation Counter: ", self.stagnation_counter)
            print("Just Applied Penalty (from prev gen): ", getattr(self, 'just_applied_penalty', False))

        if self.config.Statistics.save_best_individual_from_generation:
            folder = self.config.Statistics.save_best_individual_from_generation
            best_ind_name = 'best_ind_gen{}'.format(self.current_generation - 1)
            best_ind = self.population.fittest_individual
            save_mario(folder, best_ind_name, best_ind)

        if self.config.Statistics.save_population_stats:
            fname = self.config.Statistics.save_population_stats
            save_stats(self.population, fname, self.current_generation)

        # Stagnation check
        if len(self.fitness_history) >= 1:
            previous_max_fitness = self.fitness_history[-1]
            current_max_fitness = self.population.fittest_individual.fitness
            if abs(current_max_fitness - previous_max_fitness) < 1e-6:
                self.stagnation_counter += 1
            else:
                self.stagnation_counter = 0
        else:
            self.stagnation_counter = 0

        penalty_applied = False
        num_extinct = 0  # Track number of individuals removed in extinction
        if self.stagnation_counter >= self.stagnation_threshold:
            print(f"Found stagnation in fitness! Applying penalty...")
            penalty_factor = random.uniform(0.5, 0.8)
            penalty_value = random.uniform(1000,10000)
            if args.debug:
                print(f"Applying fixed penalty: factor={penalty_factor}, value={penalty_value}")
            for individual in self.population.individuals:
                old_fitness = individual._fitness
                individual._fitness *= penalty_factor
                individual._fitness -= penalty_value
                if individual._fitness < 0:
                    individual._fitness = 0
                if args.debug:
                    print(f"Individual fitness: {old_fitness:.1f} -> {individual._fitness:.1f}")

            # Plateau detection for level 4-1
            if self.config.Misc.level == "4-1":
                max_dist = self.population.fittest_individual.farthest_x if self.population.individuals else 0
                if 3250 <= max_dist <= 3350:
                    print("Detected plateau at ~3300! Applying extra disruption...")
                    penalty_value *= 2
                    self.high_mutation_generations = 10

            # Remove top-performing individuals
            remove_percent = 0.1 # remove top 10%
            pop_size = len(self.population.individuals)
            num_to_remove = max(1, int(pop_size * remove_percent))
            if args.debug:
                print(f"Removing top {num_to_remove} individuals (top {remove_percent*100}%) after penalty")
            # sorted_individuals = self.population.individuals
            # sorted_individuals = sorted(self.population.individuals, key=lambda ind: ind._fitness, reverse=True)
            # to_remove = sorted_individuals[:num_to_remove]
            to_remove = random.sample(self.population.individuals, num_to_remove)
            for ind in to_remove:
                self.population.individuals.remove(ind)
                if args.debug:
                    print(f"Removed individual with fitness: {ind._fitness}")

            new_pop_size = len(self.population.individuals)
            if args.debug:
                print(f"Population size after removal: {new_pop_size} (was {pop_size})")
            if new_pop_size > 0:
                print(f"New fittest individual fitness: {self.population.fittest_individual.fitness:.1f}")
            else:
                print("Warning: Population empty after removal - may cause issues")

            # Extinction event
            extinction_prob = 0.8  # Reduced probability for better control
            if random.random() < extinction_prob:
                print("Triggering extinction event!")
                extinction_remove_percent = random.uniform(0.3, 0.7)
                num_extinct = max(1, int(new_pop_size * extinction_remove_percent))
                if args.debug:
                    print(f"Extincting {num_extinct} random individuals ({extinction_remove_percent*100:.1f}%)")
                
                random.shuffle(self.population.individuals)
                self.population.individuals = self.population.individuals[num_extinct:]
                new_pop_size = len(self.population.individuals)
                if args.debug:
                    print(f"Population size after extinction: {new_pop_size}")

            self.stagnation_counter = 0
            penalty_applied = True
            if not hasattr(self, 'high_mutation_generations'):
                self.high_mutation_generations = 5

        # Store current max fitness
        current_max_fitness = self.population.fittest_individual.fitness if self.population.individuals else 0
        self.fitness_history.append(current_max_fitness)

        if args.debug:
            print(f"Fitness history (last 3): {self.fitness_history[-3:]}")

        if penalty_applied:
            self.just_applied_penalty = True
        elif len(self.fitness_history) >= 2 and abs(self.fitness_history[-1] - self.fitness_history[-2]) > 1e-6:
            self.just_applied_penalty = False

        # Mutation rate and scale
        mutation_rate = self.config.Mutation.mutation_rate
        scale = self.config.Mutation.gaussian_mutation_scale

        if self.config.Mutation.mutation_rate_type == 'dynamic':
            mutation_schedule = {
                0: 0.2,
                150: 0.15,
                200: 0.1,
                300: 0.05,
            }
            for gen_threshold, rate in sorted(mutation_schedule.items(), reverse=True):
                if self.current_generation >= gen_threshold:
                    mutation_rate = rate
                    break

        if hasattr(self, 'high_mutation_generations') and self.high_mutation_generations > 0:
            mutation_rate *= 10.0
            self.high_mutation_generations -= 1
            if args.debug:
                print(f"Applying high mutation rate for {self.high_mutation_generations} more generations")
        mutation_rate = min(mutation_rate, 0.5)

        scale_schedule = {
            0: 1.0,
            150: 0.7,
            250: 0.5,
            350: 0.3
        }
        decayed_scale = scale
        for gen_threshold, scale_value in sorted(scale_schedule.items(), reverse=True):
            if self.current_generation >= gen_threshold:
                decayed_scale = scale_value
                break

        if args.debug:
            print(f"Effective Mutation Rate: {mutation_rate}, Mutation Scale: {decayed_scale}")

        # Selection
        # self.population.individuals = roulette_wheel_selection(self.population, self.config.Selection.num_parents)
        self.population.individuals = tournament_selection(self.population, self.config.Selection.num_parents, tournament_size=20)
        random.shuffle(self.population.individuals)

        next_pop = []

        # Parents + offspring (plus strategy)
        if self.config.Selection.selection_type == 'plus':
            for individual in self.population.individuals:
                individual.lifespan -= 1
                if individual.lifespan > 0:
                    m = Mario(
                        individual.config,
                        individual.network.params,
                        individual.hidden_layer_architecture,
                        individual.hidden_activation,
                        individual.output_activation,
                        individual.lifespan
                    )
                    if args.debug:
                        m.name = f'{individual.name}_life{individual.lifespan}'
                        m.debug = True
                    next_pop.append(m)

        # Calculate target offspring size, accounting for extinct individuals
        target_offspring_size = self._next_gen_size - len(next_pop) - num_extinct
        if num_extinct > 0:
            if args.debug:
                print(f"Adjusted target offspring size to {target_offspring_size} to account for {num_extinct} extinct individuals")

        # Generate offspring
        num_loaded = 0
        while len(next_pop) < (self._next_gen_size - num_extinct):
            if len(next_pop) + 2 > (self._next_gen_size - num_extinct):  # Change 1: Prevent overshooting
            # Avoid adding a pair if it would overshoot
                break
            selection = self.config.Crossover.crossover_selection
            if selection == 'tournament':
                p1, p2 = tournament_selection(self.population, 2, self.config.Crossover.tournament_size)
            elif selection == 'roulette':
                p1, p2 = roulette_wheel_selection(self.population, 2)
            else:
                raise Exception(f'crossover_selection "{selection}" is not supported')

            L = len(p1.network.layer_nodes)
            c1_params = {}
            c2_params = {}

            for l in range(1, L):
                p1_W_l = p1.network.params['W' + str(l)]
                p2_W_l = p2.network.params['W' + str(l)]
                p1_b_l = p1.network.params['b' + str(l)]
                p2_b_l = p2.network.params['b' + str(l)]

                c1_W_l, c2_W_l, c1_b_l, c2_b_l = self._crossover(p1_W_l, p2_W_l, p1_b_l, p2_b_l)

                self._mutation(c1_W_l, c2_W_l, c1_b_l, c2_b_l, mutation_rate, decayed_scale)

                c1_params['W' + str(l)] = np.clip(c1_W_l, -1, 1)
                c2_params['W' + str(l)] = np.clip(c2_W_l, -1, 1)
                c1_params['b' + str(l)] = np.clip(c1_b_l, -1, 1)
                c2_params['b' + str(l)] = np.clip(c2_b_l, -1, 1)

            c1 = Mario(self.config, c1_params, p1.hidden_layer_architecture, p1.hidden_activation, p1.output_activation, self.config.Selection.lifespan)
            c2 = Mario(self.config, c2_params, p2.hidden_layer_architecture, p2.hidden_activation, p2.output_activation, self.config.Selection.lifespan)

            if args.debug:
                c1_name = f'm{num_loaded}_new'
                c1.name = c1_name
                c1.debug = True
                num_loaded += 1
                c2_name = f'm{num_loaded}_new'
                c2.name = c2_name
                c2.debug = True
                num_loaded += 1

            next_pop.extend([c1, c2])

        # Inject random immigrants to replace extinct individuals
        if num_extinct > 0:
            if args.debug:
                print(f"Injecting {num_extinct} random immigrants with jump bias to replace extinct individuals")
            remaining_slots = self._next_gen_size - len(next_pop)
            for _ in range(min(num_extinct, remaining_slots)):
                random_params = {}
                input_size = 80
                hidden_sizes = [9]
                output_size = 6
                layer_nodes = [input_size] + hidden_sizes + [output_size]
                L = len(layer_nodes) - 1

                prev_size = input_size
                for l in range(1, L + 1):
                    layer_size = layer_nodes[l]
                    random_params['W' + str(l)] = np.random.uniform(-1, 1, (layer_size, prev_size))
                    random_params['b' + str(l)] = np.random.uniform(-1, 1, (layer_size, 1))
                    prev_size = layer_size

                jump_index = 4
                bias_multiplier = 20
                if args.debug:
                    print(f"Applying jump bias (index={jump_index}, multiplier={bias_multiplier}) to immigrant {_ + 1}")

                output_bias_key = 'b' + str(L)
                random_params[output_bias_key][jump_index, 0] = np.abs(random_params[output_bias_key][jump_index, 0]) * bias_multiplier
                random_params[output_bias_key][jump_index, 0] = min(random_params[output_bias_key][jump_index, 0], 1)

                output_weight_key = 'W' + str(L)
                random_params[output_weight_key][jump_index, :] *= bias_multiplier
                np.clip(random_params[output_weight_key], -1, 1, out=random_params[output_weight_key])

                immigrant = Mario(
                    self.config,
                    random_params,
                    hidden_sizes,
                    self.config.NeuralNetwork.hidden_node_activation,
                    self.config.NeuralNetwork.output_node_activation,
                    self.config.Selection.lifespan
                )
                if args.debug:
                    immigrant.name = f'immigrant_jumpbiased_{num_loaded}'
                    immigrant.debug = True
                    num_loaded += 1
                next_pop.append(immigrant)

        # Finalize next generation
        if len(next_pop) != self._next_gen_size:
            print(f"Warning: Population size ({len(next_pop)}) does not match target size ({self._next_gen_size})")
        random.shuffle(next_pop)
        self.population.individuals = next_pop


        if args.debug and self.population.individuals:
            avg_diversity = sum(-sum((count / ind.total_actions) * math.log2(count / ind.total_actions)
                                for count in ind.action_counts.values() if count > 0) / math.log2(6)
                            for ind in self.population.individuals if ind.total_actions > 0) / len(self.population.individuals)
        print(f"Average normalized action diversity: {avg_diversity:.2f}")

        print("**********************************************************************************************************************************************************************************")


    def _crossover(self, parent1_weights: np.ndarray, parent2_weights: np.ndarray,
                parent1_bias: np.ndarray, parent2_bias: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        eta = self.config.Crossover.sbx_eta

        # SBX weights and bias
        child1_weights, child2_weights = SBX(parent1_weights, parent2_weights, eta)
        child1_bias, child2_bias =  SBX(parent1_bias, parent2_bias, eta)

        return child1_weights, child2_weights, child1_bias, child2_bias

    def _mutation(self, child1_weights: np.ndarray, child2_weights: np.ndarray,
            child1_bias: np.ndarray, child2_bias: np.ndarray,
            mutation_rate: float, scale: float) -> None:

    #    ! the mutaion rate and decay rate realted function are on the next_generation funcion. They are there to make logging easier.
        
        # Mutate weights
        gaussian_mutation(child1_weights, mutation_rate, scale=scale)
        gaussian_mutation(child2_weights, mutation_rate, scale=scale)

        # Mutate bias
        gaussian_mutation(child1_bias, mutation_rate, scale=scale)
        gaussian_mutation(child2_bias, mutation_rate, scale=scale)

    def _increment_generation(self) -> None:
        self.current_generation += 1
        if not args.no_display:
            txt = "<font color='red'>" + str(self.current_generation + 1) + '</font>'
            self.info_window.generation.setText(txt)

        

def parse_args():
    parser = argparse.ArgumentParser(description='Super Mario Bros AI')

    # Config
    parser.add_argument('-c', '--config', dest='config', required=False, help='config file to use')
    # Load arguments
    parser.add_argument('--load-file', dest='load_file', required=False, help='/path/to/population that you want to load individuals from')
    parser.add_argument('--load-inds', dest='load_inds', required=False, help='[start,stop] (inclusive) or ind1,ind2,... that you wish to load from the file')
    # No display
    parser.add_argument('--no-display', dest='no_display', required=False, default=False, action='store_true', help='If set, there will be no Qt graphics displayed and FPS is increased to max')
    # Debug
    parser.add_argument('--debug', dest='debug', required=False, default=False, action='store_true', help='If set, certain debug messages will be printed')
    # Replay arguments
    parser.add_argument('--replay-file', dest='replay_file', required=False, default=None, help='/path/to/population that you want to replay from')
    parser.add_argument('--replay-inds', dest='replay_inds', required=False, default=None, help='[start,stop] (inclusive) or ind1,ind2,ind50,... or [start,] that you wish to replay from file')

    args = parser.parse_args()
    
    load_from_file = bool(args.load_file) and bool(args.load_inds)
    replay_from_file = bool(args.replay_file) and bool(args.replay_inds)

    # Load from file checks
    if bool(args.load_file) ^ bool(args.load_inds):
        parser.error('--load-file and --load-inds must be used together.')
    if load_from_file:
        # Convert the load_inds to be a list
        # Is it a range?
        if '[' in args.load_inds and ']' in args.load_inds:
            args.load_inds = args.load_inds.replace('[', '').replace(']', '')
            ranges = args.load_inds.split(',')
            start_idx = int(ranges[0])
            end_idx = int(ranges[1])
            args.load_inds = list(range(start_idx, end_idx + 1))
        # Otherwise it's a list of individuals to load
        else:
            args.load_inds = [int(ind) for ind in args.load_inds.split(',')]

    # Replay from file checks
    if bool(args.replay_file) ^ bool(args.replay_inds):
        parser.error('--replay-file and --replay-inds must be used together.')
    if replay_from_file:
        # Convert the replay_inds to be a list
        # is it a range?
        if '[' in args.replay_inds and ']' in args.replay_inds:
            args.replay_inds = args.replay_inds.replace('[', '').replace(']', '')
            ranges = args.replay_inds.split(',')
            has_end_idx = bool(ranges[1])
            start_idx = int(ranges[0])
            # Is there an end idx? i.e. [12,15]
            if has_end_idx:
                end_idx = int(ranges[1])
                args.replay_inds = list(range(start_idx, end_idx + 1))
            # Or is it just a start? i.e. [12,]
            else:
                end_idx = start_idx
                for fname in os.listdir(args.replay_file):
                    if fname.startswith('best_ind_gen'):
                        ind_num = int(fname[len('best_ind_gen'):])
                        if ind_num > end_idx:
                            end_idx = ind_num
                args.replay_inds = list(range(start_idx, end_idx + 1))
        # Otherwise it's a list of individuals
        else:
            args.replay_inds = [int(ind) for ind in args.replay_inds.split(',')]

    if replay_from_file and load_from_file:
        parser.error('Cannot replay and load from a file.')

    # Make sure config AND/OR [(load_file and load_inds) or (replay_file and replay_inds)]
    if not (bool(args.config) or (load_from_file or replay_from_file)):
        parser.error('Must specify -c and/or [(--load-file and --load-inds) or (--replay-file and --replay-inds)]')

    return args

if __name__ == "__main__":
    global args
    args = parse_args()
    config = None
    if args.config:
        config = Config(args.config)

    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow(config)
    sys.exit(app.exec_())


# https://spankbang.com/cgffn/playlist/boom/