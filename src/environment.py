class GridWorld:
    def __init__(self):
        # Set up the grid
        self.height = 5
        self.width = 5
        self.start_position = (0, 0)
        self.goal_position = (4, 4)
        self.obstacles = {(1, 1), (2, 1), (3, 3)}
        self.agent_position = self.start_position

    def reset(self):
        # Reset agent to start
        self.agent_position = self.start_position
        return self.agent_position
    
    def step(self, action):
        action_deltas = {
            0: (-1, 0),   #up
            1: (1, 0),    #down
            2: (0, -1),   #left
            3: (0, 1),    #right
        }

        # Check for invalid actions
        if action not in action_deltas:
            raise ValueError(f"Invalid action: {action}")
        
        # current position
        current_row, current_col = self.agent_position

        # Movement amount based on action
        row_change, col_change = action_deltas[action]

        # Target candidate location
        next_row = current_row + row_change
        next_col = current_col + col_change
        next_position = (next_row, next_col)

        # Check if the candidate position is within the map boundaries
        is_inside = (0 <= next_row < self.height and 0 <= next_col < self.width)

        # Do not move if out of bounds or blocked by an obstacle
        if not is_inside or next_position in self.obstacles:
            reward = -1.0
            done = False
            return self.agent_position, reward, done
        # If it is a valid location, actually move
        self.agent_position = next_position

        # Check if the goal has been reached
        if self.agent_position == self.goal_position:
            reward = 10.0
            done = True
        else:
            reward = -0.1
            done = False
        return self.agent_position, reward, done
    
    def render(self):
        # Print the current grid
        for row in range(self.height):
            row_symbols = []

            for col in range(self.width):
                position = (row, col)

                # Choose a symbol for each position
                if position == self.agent_position:
                    symbol = "A"
                elif position == self.goal_position:
                    symbol = "G"
                elif position in self.obstacles:
                    symbol = "#"
                else:
                    symbol = "."

                row_symbols.append(symbol)

            # Print one row
            print(" ".join(row_symbols))

        print()

    def state_to_index(self, state):
        # Change state to index
        row, col = state
        return row * self.width + col
    
    def index_to_state(self, index):
        # Change index to state
        row = index // self.width
        col = index % self.width
        return row, col