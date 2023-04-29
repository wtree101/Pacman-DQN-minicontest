# import pacman game 
#from pacman import Directions
from game import Directions
from game import Agent
import game
import numpy as np
from captureAgents import CaptureAgent
from game import Actions
class PacmanUtils(CaptureAgent):

    def get_value(self, direction):
        if direction == Directions.NORTH:
            return 0.
        if direction == Directions.EAST:
            # if self.isred:
            #     return 1.
            # else:
            #     return 3.
            return 1.
        if direction == Directions.SOUTH:
            return 2.
        if direction == Directions.WEST:
            # if self.isred:
            #     return 3.
            # else:
            #     return 1.
            return 3.
        if direction == Directions.STOP:
            return 4.
    def ReverseAction(self, a):
        if self.isred:
            return a 
        if a==1:
            return 3
        if a==3:
            return 1
        return a 

    def get_direction(self, value):
        if value == 0.:
            return Directions.NORTH
        if value == 1.:
            # if self.isred:
            #     return Directions.EAST
            # else:
            #     return Directions.WEST

            return Directions.EAST

        if value == 2.:
            return Directions.SOUTH
        if value == 3.:
            # if self.isred:
            #     return Directions.WEST
            # else:
            #     return Directions.EAST

            return Directions.WEST

        if value == 4.:
            return Directions.STOP
			
    def observationFunction(self, state):
        # do observation
        self.terminal = False
        self.observation_step(state)

        return state
		
    def get_onehot(self, actions):
        """ Create list of vectors with 1 values at index of action in list """
        actions_onehot = np.zeros((batch_size, 4))
        for i in range(len(actions)):                                           
            actions_onehot[i][int(actions[i])] = 1      
        return actions_onehot   

    def mergeStateMatrices(self, stateMatrices):
        """ Merge state matrices to one state tensor """
        stateMatrices = np.swapaxes(stateMatrices, 0, 2)
        total = np.zeros((7, 7))
        for i in range(len(stateMatrices)):
            total += (i + 1) * stateMatrices[i] / 6
        return total

    def getStateMatrices(self, state):
        """ Return wall, ghosts, food, capsules matrices """ 
        def getWallMatrix(state):
            """ Return matrix with wall coordinates set to 1 """
            width, height = state.data.layout.width, state.data.layout.height
            grid = state.data.layout.walls
            matrix = np.zeros((height, width), dtype=np.int8)
            for i in range(grid.height):
                for j in range(grid.width):
                    # Put cell vertically reversed in matrix
                    cell = 1 if grid[j][i] else 0
                    matrix[-1-i][j] = cell
            return matrix

        def getPacmanMatrix(state):
            """ Return matrix with pacman coordinates set to 1 """
            width, height = state.data.layout.width, state.data.layout.height
            matrix = np.zeros((height, width), dtype=np.int8)

            for agentState in state.data.agentStates:
                if agentState.isPacman:
                    pos = agentState.configuration.getPosition()
                    cell = 1
                    matrix[-1-int(pos[1])][int(pos[0])] = cell

            return matrix

        def getGhostMatrix(state):
            """ Return matrix with ghost coordinates set to 1 """
            width, height = state.data.layout.width, state.data.layout.height
            matrix = np.zeros((height, width), dtype=np.int8)

            for agentState in state.data.agentStates:
                if not agentState.isPacman:
                    if not agentState.scaredTimer > 0:
                        pos = agentState.configuration.getPosition()
                        cell = 1
                        matrix[-1-int(pos[1])][int(pos[0])] = cell

            return matrix

        def getScaredGhostMatrix(state):
            """ Return matrix with ghost coordinates set to 1 """
            width, height = state.data.layout.width, state.data.layout.height
            matrix = np.zeros((height, width), dtype=np.int8)

            for agentState in state.data.agentStates:
                if not agentState.isPacman:
                    if agentState.scaredTimer > 0:
                        pos = agentState.configuration.getPosition()
                        cell = 1
                        matrix[-1-int(pos[1])][int(pos[0])] = cell

            return matrix

        def getFoodMatrix(state):
            """ Return matrix with food coordinates set to 1 """
            width, height = state.data.layout.width, state.data.layout.height
            grid = state.data.food
            matrix = np.zeros((height, width), dtype=np.int8)

            for i in range(grid.height):
                for j in range(grid.width):
                    # Put cell vertically reversed in matrix
                    cell = 1 if grid[j][i] else 0
                    matrix[-1-i][j] = cell

            return matrix

        def getCapsulesMatrix(state):
            """ Return matrix with capsule coordinates set to 1 """
            width, height = state.data.layout.width, state.data.layout.height
            matrix = np.zeros((height, width), dtype=np.int8)
           # matrix[:,int(state.data.layout.width/2):(state.data.layout.width-1)] = 1
            #grid = state.data.capsules
            #print(state.data.capsules)
            for capsule in state.data.capsules:
                pos = capsule
                cell = 1
                matrix[-1-int(pos[1])][int(pos[0])] = cell
            #print(matrix)
            return matrix
        
        def getRedAreaMatrix(state):  # 唯一的能帮助表示新环境的feature 但是和state没有关系诶
            """ Return matrix with capsule coordinates set to 1 """
            width, height = state.data.layout.width, state.data.layout.height
            #capsules = state.data.layout.capsules
            matrix = np.zeros((height, width), dtype=np.int8)
            cell = 1
            matrix[:,int(width/2):width] = cell
            #print(matrix)
            return matrix


        def getselfMatrix(state,self_num): 
            width, height = state.data.layout.width, state.data.layout.height
            #capsules = state.data.layout.capsules
            matrix = np.zeros((height, width), dtype=np.int8)
            myState = state.getAgentState(self_num)
            pos = myState.configuration.getPosition()
            cell = 1
            matrix[-1-int(pos[1])][int(pos[0])] = cell
            #print(matrix)
            return matrix

        



        # Create observation matrix as a combination of
        # wall, pacman, ghost, food and capsule matrices
        # width, height = state.data.layout.width, state.data.layout.height 
        width, height = state.data.layout.width, state.data.layout.height #? 
        observation = np.zeros((8, height, width))

        observation[0] = getWallMatrix(state)
        observation[1] = getPacmanMatrix(state)
        observation[2] = getGhostMatrix(state)
        observation[3] = getScaredGhostMatrix(state)
        observation[4] = getFoodMatrix(state)
        observation[5] = getCapsulesMatrix(state)
        observation[6] = getRedAreaMatrix(state)
        observation[7] = getselfMatrix(state,self.index)
        
        return observation
    
    def ReverseStateMatrices(self, stateMatrix):
        if self.isred:
            return stateMatrix
        reversed = stateMatrix.copy()
        for i in range(8):
            reversed[i] = np.fliplr(stateMatrix[i])
        return reversed


    def registerInitialState(self, state): # inspects the starting state
        # Reset reward
        self.last_score = 0
        self.current_score = 0
        self.last_reward = 0.
        self.episode_reward = 0

        # Reset state
        self.last_state = None
        self.current_state = self.getStateMatrices(state)

        # Reset actions
        self.last_action = None

        # Reset vars
        self.terminal = None
        self.won = True
        self.Q_global = []
        self.delay = 0

        # Next
        self.frame = 0
        self.episode_number += 1
        # width, height = state.data.layout.width, state.data.layout.height   
        # print((width, height, 8*width*height))

    def getAction(self, state):
        move = self.getMove(state)

        # check for illegal moves
        legal = state.getLegalActions(0)
        if move not in legal:
            move = Directions.STOP
        return move
    



class PacmanUtils_2(CaptureAgent):

    def get_value(self, direction):
        if (self.isred==0) and (direction != 'Stop'):
            direction = Actions.reverseDirection(direction)
        if direction == Directions.NORTH:
            return 0.
        if direction == Directions.EAST:
            return 1.
        if direction == Directions.SOUTH:
            return 2.
        if direction == Directions.WEST:            
            return 3.
        if direction == Directions.STOP:
            return 4.
    def ReverseAction(self, a):
        if self.isred:
            return a 
        if a==1:
            return 3
        if a==3:
            return 1
        return a 

    def get_direction(self, value):
          
        if value == 0.:
            Move = Directions.NORTH
        if value == 1.:
            
            Move = Directions.EAST

        if value == 2.:
            Move = Directions.SOUTH
        if value == 3.:
            Move = Directions.WEST

        if value == 4.:
            Move = Directions.STOP
        
        if self.isred==0 and Move != 'Stop':
            return Actions.reverseDirection(Move)
        else:
            return Move
        
            
    def observationFunction(self, state):
        # do observation
        self.terminal = False
        self.observation_step(state)

        return state
        
    def get_onehot(self, actions):
        """ Create list of vectors with 1 values at index of action in list """
        actions_onehot = np.zeros((batch_size, 4))
        for i in range(len(actions)):                                           
            actions_onehot[i][int(actions[i])] = 1      
        return actions_onehot   

    def mergeStateMatrices(self, stateMatrices):
        """ Merge state matrices to one state tensor """
        stateMatrices = np.swapaxes(stateMatrices, 0, 2)
        total = np.zeros((7, 7))
        for i in range(len(stateMatrices)):
            total += (i + 1) * stateMatrices[i] / 6
        return total

    def getStateMatrices(self, state):
        """ Return wall, ghosts, food, capsules matrices """ 
        def getWallMatrix(state):
            """ Return matrix with wall coordinates set to 1 """
            width, height = state.data.layout.width, state.data.layout.height
            grid = state.data.layout.walls
            matrix = np.zeros((height, width), dtype=np.int8)
            for i in range(grid.height):
                for j in range(grid.width):
                    # Put cell vertically reversed in matrix
                    cell = 1 if grid[j][i] else 0
                    matrix[-1-i][j] = cell
            return matrix

        def getPacmanMatrix(state):
            """ Return matrix with pacman coordinates set to 1 """
            width, height = state.data.layout.width, state.data.layout.height
            matrix = np.zeros((height, width), dtype=np.int8)

            for agentState in state.data.agentStates:
                if agentState.isPacman:
                    pos = agentState.configuration.getPosition()
                    cell = 1
                    matrix[-1-int(pos[1])][int(pos[0])] = cell

            return matrix

        def getGhostMatrix(state):
            """ Return matrix with ghost coordinates set to 1 """
            width, height = state.data.layout.width, state.data.layout.height
            matrix = np.zeros((height, width), dtype=np.int8)

            for agentState in state.data.agentStates:
                if not agentState.isPacman:
                    if not agentState.scaredTimer > 0:
                        pos = agentState.configuration.getPosition()
                        cell = 1
                        matrix[-1-int(pos[1])][int(pos[0])] = cell

            return matrix

        def getScaredGhostMatrix(state):
            """ Return matrix with ghost coordinates set to 1 """
            width, height = state.data.layout.width, state.data.layout.height
            matrix = np.zeros((height, width), dtype=np.int8)

            for agentState in state.data.agentStates:
                if not agentState.isPacman:
                    if agentState.scaredTimer > 0:
                        pos = agentState.configuration.getPosition()
                        cell = 1
                        matrix[-1-int(pos[1])][int(pos[0])] = cell

            return matrix

        def getFoodMatrix(state):
            """ Return matrix with food coordinates set to 1 """
            width, height = state.data.layout.width, state.data.layout.height
            grid = state.data.food
            matrix = np.zeros((height, width), dtype=np.int8)

            for i in range(grid.height):
                for j in range(grid.width):
                    # Put cell vertically reversed in matrix
                    cell = 1 if grid[j][i] else 0
                    matrix[-1-i][j] = cell

            return matrix

        def getCapsulesMatrix(state):
            """ Return matrix with capsule coordinates set to 1 """
            width, height = state.data.layout.width, state.data.layout.height
            matrix = np.zeros((height, width), dtype=np.int8)
        # matrix[:,int(state.data.layout.width/2):(state.data.layout.width-1)] = 1
            #grid = state.data.capsules
            #print(state.data.capsules)
            for capsule in state.data.capsules:
                pos = capsule
                cell = 1
                matrix[-1-int(pos[1])][int(pos[0])] = cell
            #print(matrix)
            return matrix
        
        def getRedAreaMatrix(state,isred):  # 唯一的能帮助表示新环境的feature 但是和state没有关系诶
            """ Return matrix with capsule coordinates set to 1 """
            width, height = state.data.layout.width, state.data.layout.height
            #capsules = state.data.layout.capsules
            matrix = np.zeros((height, width), dtype=np.int8)
            cell = 1
            if isred:
                matrix[:,int(width/2):width] = cell
            else:
                matrix[:,0:int(width/2)] = cell

            #print(matrix)
            return matrix


        def getselfMatrix(state,self_num): 
            width, height = state.data.layout.width, state.data.layout.height
            #capsules = state.data.layout.capsules
            matrix = np.zeros((height, width), dtype=np.int8)
            myState = state.getAgentState(self_num)
            pos = myState.configuration.getPosition()
            cell = 1
            matrix[-1-int(pos[1])][int(pos[0])] = cell
            #print(matrix)
            return matrix

        



        # Create observation matrix as a combination of
        # wall, pacman, ghost, food and capsule matrices
        # width, height = state.data.layout.width, state.data.layout.height 
        width, height = state.data.layout.width, state.data.layout.height #? 
        observation = np.zeros((8, height, width))

        observation[0] = getWallMatrix(state)
        observation[1] = getPacmanMatrix(state)
        observation[2] = getGhostMatrix(state)
        observation[3] = getScaredGhostMatrix(state)
        observation[4] = getFoodMatrix(state)
        observation[5] = getCapsulesMatrix(state)
        observation[6] = getRedAreaMatrix(state,self.isred)
        observation[7] = getselfMatrix(state,self.index)
        
        return observation
    
    def ReverseStateMatrices(self, stateMatrix):
        if self.isred:
            return stateMatrix
        reversed = stateMatrix.copy()
        for i in range(8):
            reversed[i] = np.flipud(np.fliplr(stateMatrix[i]))
        return reversed


    def registerInitialState(self, state): # inspects the starting state
        # Reset reward
        self.last_score = 0
        self.current_score = 0
        self.last_reward = 0.
        self.episode_reward = 0

        # Reset state
        self.last_state = None
        self.current_state = self.getStateMatrices(state)

        # Reset actions
        self.last_action = None

        # Reset vars
        self.terminal = None
        self.won = True
        self.Q_global = []
        self.delay = 0

        # Next
        self.frame = 0
        self.episode_number += 1
        # width, height = state.data.layout.width, state.data.layout.height   
        # print((width, height, 8*width*height))

    def getAction(self, state):
        move = self.getMove(state)

        # check for illegal moves
        legal = state.getLegalActions(self.index)
        if move not in legal:
            move = Directions.STOP
        return move