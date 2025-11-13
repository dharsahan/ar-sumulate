import cv2
import mediapipe as mp
import pygame
from pygame.locals import *
import math

# Initialize Pygame
pygame.init()

# Screen dimensions
WIDTH, HEIGHT = 800, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("AR Hand Tracking Simulation")

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
BLUE = (0, 0, 255)
RED = (255, 0, 0)
GREEN = (0, 255, 0)

class Cube:
    def __init__(self, position=(WIDTH/2, HEIGHT/2, 0), size=50):
        self.points = [
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1]
        ]
        self.edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7)
        ]
        self.angle_x = 0
        self.angle_y = 0
        self.angle_z = 0
        self.position = position
        self.size = size
        self.held = False
        self.pinching = False

    def update(self, hand_pos=None, hand_closed=False, pinch_info=None):
        if pinch_info:
            pinch_dist, pinch_center = pinch_info
            if pinch_dist < 100: # Threshold to detect a pinch
                self.pinching = True
                self.held = False # Disable grabbing if pinching
                self.size = pinch_dist
                self.position = (pinch_center[0], pinch_center[1], self.position[2])
            else:
                self.pinching = False
        else:
            self.pinching = False

        if not self.pinching:
            is_close = False
            if hand_pos:
                dist = math.sqrt((self.position[0] - hand_pos[0])**2 + (self.position[1] - hand_pos[1])**2)
                if dist < self.size * 2:
                    is_close = True

            if hand_closed and is_close:
                self.held = True
            elif not hand_closed:
                self.held = False

        if self.held and hand_pos:
            self.position = (hand_pos[0], hand_pos[1], self.position[2])
        
        if not self.held and not self.pinching:
            # Rotate only when not held or pinching
            self.angle_x += 0.01
            self.angle_y += 0.01
            self.angle_z += 0.01


    def draw(self, surface):
        if self.pinching:
            color = GREEN
        elif self.held:
            color = RED
        else:
            color = BLUE
            
        rotated_points = []
        for point in self.points:
            # Rotate X
            y = point[1] * math.cos(self.angle_x) - point[2] * math.sin(self.angle_x)
            z = point[1] * math.sin(self.angle_x) + point[2] * math.cos(self.angle_x)
            # Rotate Y
            x = point[0] * math.cos(self.angle_y) + z * math.sin(self.angle_y)
            z = -point[0] * math.sin(self.angle_y) + z * math.cos(self.angle_y)
            # Rotate Z
            new_x = x * math.cos(self.angle_z) - y * math.sin(self.angle_z)
            new_y = x * math.sin(self.angle_z) + y * math.cos(self.angle_z)
            
            rotated_points.append((new_x, new_y, z))

        projected_points = []
        for point in rotated_points:
            x, y, z = point
            # Perspective Projection
            distance = 5
            factor = distance / (z + distance) if z + distance != 0 else 1
            
            px = self.position[0] + (x * self.size * factor)
            py = self.position[1] + (y * self.size * factor)
            projected_points.append((px, py))

        for edge in self.edges:
            p1 = projected_points[edge[0]]
            p2 = projected_points[edge[1]]
            pygame.draw.line(surface, color, p1, p2, 2)


# MediaPipe Hand Tracking
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# OpenCV Webcam
cap = cv2.VideoCapture(0)

def is_hand_closed(hand_landmarks):
    """Checks if the hand is closed based on finger landmark positions."""
    index_tip = hand_landmarks.landmark[8]
    middle_tip = hand_landmarks.landmark[12]
    ring_tip = hand_landmarks.landmark[16]
    pinky_tip = hand_landmarks.landmark[20]

    index_mcp = hand_landmarks.landmark[5]
    middle_mcp = hand_landmarks.landmark[9]
    ring_mcp = hand_landmarks.landmark[13]
    pinky_mcp = hand_landmarks.landmark[17]

    closed = (index_tip.y > index_mcp.y and
              middle_tip.y > middle_mcp.y and
              ring_tip.y > ring_mcp.y and
              pinky_tip.y > pinky_mcp.y)
    
    return closed

def get_pinch_info(hand_landmarks):
    """Calculates the distance and center of a pinch gesture."""
    thumb_tip = hand_landmarks.landmark[4]
    index_tip = hand_landmarks.landmark[8]

    x1, y1 = thumb_tip.x * WIDTH, thumb_tip.y * HEIGHT
    x2, y2 = index_tip.x * WIDTH, index_tip.y * HEIGHT

    dist = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    return dist, (center_x, center_y)


def main():
    """Main function to run the simulation."""
    running = True
    cube = Cube()

    while running and cap.isOpened():
        for event in pygame.event.get():
            if event.type == QUIT:
                running = False

        success, image = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue

        image = cv2.flip(image, 1)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)

        screen.fill(BLACK)
        
        hand_pos_for_cube = None
        hand_is_closed = False
        pinch_info = None

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]

            palm_landmark = hand_landmarks.landmark[9]
            hand_pos_for_cube = (palm_landmark.x * WIDTH, palm_landmark.y * HEIGHT, palm_landmark.z)

            hand_is_closed = is_hand_closed(hand_landmarks)
            pinch_info = get_pinch_info(hand_landmarks)

            # Draw hand landmarks using MediaPipe
            mp_drawing.draw_landmarks(
                image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        
        # Convert back to pygame surface and display
        image_surface = pygame.surfarray.make_surface(cv2.cvtColor(image, cv2.COLOR_BGR2RGB).swapaxes(0, 1))
        screen.blit(image_surface, (0, 0))
        
        # Update and draw the cube
        cube.update(hand_pos_for_cube, hand_is_closed, pinch_info)
        cube.draw(screen)


        pygame.display.flip()

    # Clean up
    cap.release()
    hands.close()
    pygame.quit()

if __name__ == '__main__':
    main()
