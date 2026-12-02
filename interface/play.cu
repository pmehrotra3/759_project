// ---------------------------------------------------------------------------
// play.cu
//
// Play Othello by hand against yourself in the terminal, to try the rules in
// othello.cuh. Built with the normal compiler:  make play && ./play
// ---------------------------------------------------------------------------
#include "othello.cuh"   // the board and the rules
#include <cstdio>        // printf, scanf

// Print the board: X = black, O = white, . = legal move, - = empty
void print_board(const Board& b) {
    uint64_t me    = (b.side == 0) ? b.black : b.white;   // discs of the player to move
    uint64_t opp   = (b.side == 0) ? b.white : b.black;   // discs of the other player
    uint64_t legal = legal_moves(me, opp);                // squares the player to move can play

    printf("  a b c d e f g h\n");                        // the column letters
    for (int row = 0; row < 8; row++) {                   // every row, top to bottom
        printf("%d ", 8 - row);                    // row 0 is the top (rank 8)
        for (int col = 0; col < 8; col++) {               // every square in the row
            uint64_t bit = 1ULL << (row * 8 + col);       // this square as a bit
            if (b.black & bit) {                          // a black disc
                printf("X ");                             // X
            } else if (b.white & bit) {                   // a white disc
                printf("O ");                             // O
            } else if (legal & bit) {                     // an empty square the mover can play
                printf(". ");                             // dot
            } else {                                      // an empty square
                printf("- ");                             // dash
            }
        }
        printf("\n");                                     // end of the row
    }
    printf("%s to move\n\n", b.side == 0 ? "Black (X)" : "White (O)");   // whose turn it is
}

// Read moves from the keyboard until the game ends or the input stops.
int main() {
    Board b = { (1ULL << 27) | (1ULL << 36),   // black: d5, e4
                (1ULL << 28) | (1ULL << 35),   // white: e5, d4
                0 };                           // black to move
    print_board(b);                                       // show the start position

    char in[8];                                           // the typed move
    printf("Your move (like d3): ");                      // ask for the first move
    while (scanf("%7s", in) == 1) {                       // read one word at a time until the input ends
        int col = in[0] - 'a';                 // 'd' -> 3
        int row = 8 - (in[1] - '0');           // '3' -> row 5
        int sq  = row * 8 + col;                          // the square number

        uint64_t me    = (b.side == 0) ? b.black : b.white;   // discs of the player to move
        uint64_t opp   = (b.side == 0) ? b.white : b.black;   // discs of the other player
        uint64_t legal = legal_moves(me, opp);                // squares the player to move can play

        // Off the board or not legal
        if (col < 0 || col > 7 || row < 0 || row > 7 || !(legal & (1ULL << sq))) {
            printf("Not a legal move, try again: ");      // say so
            continue;                                     // and read another move
        }
        make_move(b, sq);                                 // play it; the turn switches

        // If the next player has no moves: pass, or stop if nobody can move
        me  = (b.side == 0) ? b.black : b.white;          // discs of the new player to move
        opp = (b.side == 0) ? b.white : b.black;          // discs of the other player
        if (!legal_moves(me, opp)) {                      // the new player cannot move
            if (!legal_moves(opp, me)) {                  // and neither can the other: game over
                print_board(b);                           // show the final position
                printf("Game over! Black (X): %d  White (O): %d\n",
                       count_discs(b.black), count_discs(b.white));   // the final disc counts
                int w = winner(b);                        // who has more discs
                if (w == 0) {                             // black
                    printf("Black (X) wins!\n");          // say so
                } else if (w == 1) {                      // white
                    printf("White (O) wins!\n");          // say so
                } else {                                  // equal
                    printf("It's a draw!\n");             // say so
                }
                break;                                    // stop reading moves
            }
            printf("No moves, pass!\n");                  // only the mover is stuck
            make_move(b, -1);                             // pass: the turn switches back
        }
        print_board(b);                                   // show the new position
        printf("Your move: ");                            // ask for the next move
    }
}
