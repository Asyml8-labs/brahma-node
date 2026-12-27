// SPDX-License-Identifier: AGPL-3.0-only
//! What the tools need of a desktop. `screen.rs` is the real one; the tests have one of their own.

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct App {
    pub pid: u32,
    pub name: String,
    /// The program: the .app bundle on a Mac, else the executable. Empty when the system will not say.
    pub path: String,
    pub front: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Installed {
    pub name: String,
    /// As `App::path`, where the system tells it.
    pub program: String,
    /// What `Desktop::open` takes.
    pub what: String,
}

/// One thing on the screen: a button, a field, a line of text.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Node {
    pub depth: usize,
    /// "button", "text_field", ... (xa11y's names)
    pub role: String,
    pub name: String,
    pub about: String,
    pub value: String,
    pub visible: bool,
    pub enabled: bool,
    pub focused: bool,
    pub selected: bool,
    pub editable: bool,
    pub password: bool,
    /// The window the owner is in.
    pub active: bool,
    pub checked: Option<bool>,
    pub expanded: Option<bool>,
    /// It can be pressed without the mouse.
    pub presses: bool,
}

pub struct Tree<H> {
    /// In reading order; each node's children follow it, one deeper.
    pub nodes: Vec<(Node, H)>,
    /// The app holds more than was read.
    pub more: bool,
}

pub struct Ready {
    /// Reading and working apps: None when it is allowed, else what the owner has to do.
    pub control: Option<String>,
    /// Pictures of apps, the same way.
    pub pictures: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Click {
    Once,
    Twice,
    Right,
}

type Res<T> = Result<T, String>;

pub trait Desktop {
    type Held: Clone;

    /// Has the system show its own question about each of the two that is asked for and missing.
    fn ready(&self, ask_control: bool, ask_pictures: bool) -> Ready;
    fn apps(&self) -> Res<Vec<App>>;
    /// Apps that can be opened.
    fn installed(&self) -> Vec<Installed>;
    fn open(&self, what: &str) -> Res<()>;
    fn read(&self, pid: u32) -> Res<Tree<Self::Held>>;
    /// The same thing as it is now, or an error if it is gone.
    fn again(&self, held: &Self::Held) -> Res<Node>;
    fn front(&self) -> Option<u32>;
    /// Brings a window to the front.
    fn raise(&self, window: &Self::Held) -> Res<()>;
    fn press(&self, held: &Self::Held) -> Res<()>;
    fn click(&self, held: &Self::Held, how: Click) -> Res<()>;
    fn focus(&self, held: &Self::Held) -> Res<()>;
    fn set_text(&self, held: &Self::Held, text: &str) -> Res<()>;
    fn insert_text(&self, held: &Self::Held, text: &str) -> Res<()>;
    /// Types with the keyboard into whatever has it.
    fn type_keys(&self, text: &str) -> Res<()>;
    fn chord(&self, held: &[&str], key: &str) -> Res<()>;
    fn scroll(&self, held: &Self::Held, dx: i32, dy: i32) -> Res<()>;
    /// A PNG of the window.
    fn picture(&self, window: &Self::Held) -> Res<Vec<u8>>;
}
